from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split
from src.inference import cache_path, forecast_neighbours, load_model, sample_candidates
from src.utils import format_seconds, log, save_json, select_device


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Sample and cache the K diffusion candidates and the GRU forecasts for val and test.'))
    parser.add_argument("--seed", type=int, default=0, help="which trained diffusion/GRU pair to use")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    device = select_device(args.device)
    diffusion = load_model(paths.checkpoints_dir / f"diffusion_seed{args.seed}" / "best.pt", device)
    gru = load_model(paths.checkpoints_dir / f"gru_seed{args.seed}" / "best.pt", device)
    base_seed = cfg.evaluation.candidate_seed + args.seed
    timings = {}
    for split in args.splits:
        data = WindowTensors(load_split(paths.processed_dir, split), device)
        tic = time.perf_counter()
        candidates = sample_candidates(diffusion, data, cfg.selection.num_candidates,
                                       cfg.evaluation.sampling_batch_size, base_seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sample_seconds = time.perf_counter() - tic
        tic = time.perf_counter()
        forecast = forecast_neighbours(gru, data, cfg.evaluation.sampling_batch_size)
        forecast_seconds = time.perf_counter() - tic
        if not (np.isfinite(candidates).all() and np.isfinite(forecast).all()):
            raise RuntimeError(f"Non-finite values in cached outputs for {split}")
        np.savez_compressed(cache_path(paths.cache_dir, args.seed, split), candidates=candidates.astype(np.float32),
                            gru_forecast=forecast.astype(np.float32))
        timings[split] = {"scenes": len(data), "sampling_seconds": sample_seconds,
                          "forecast_seconds": forecast_seconds,
                          "batched_ms_per_scene_diffusion": 1000 * sample_seconds / len(data),
                          "batched_ms_per_scene_gru": 1000 * forecast_seconds / len(data)}
        log(f"seed {args.seed} {split}: {len(data)} scenes, sampling {format_seconds(sample_seconds)}, "
            f"forecast {format_seconds(forecast_seconds)}")
    save_json({"seed": args.seed, "base_seed": base_seed, "device": str(device), "timings": timings},
              paths.cache_dir / f"seed{args.seed}_cache_info.json")


if __name__ == "__main__":
    main()
