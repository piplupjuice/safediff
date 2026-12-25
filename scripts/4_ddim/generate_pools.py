from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, subset_split
from src.inference import batch_generator, forecast_neighbours, load_model
from src.sampling import RiskGuidance, ddim_sample
from src.selection import forecast_geometry
from src.utils import format_seconds, log, save_json, select_device


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def sample_pool(model, tensors: WindowTensors, num_samples: int, num_steps: int, cfg, base_seed: int, amp: bool,
                power: float, forecast: np.ndarray | None = None, step_size: float = 0.0,
                index: np.ndarray | None = None, batch_size: int | None = None) -> np.ndarray:
    ext = cfg.extended
    batch_size = batch_size or ext.sampling_batch_size
    order = np.arange(len(tensors)) if index is None else index
    device, out = tensors.device, []
    for b, start in enumerate(range(0, len(order), batch_size)):
        rows = order[start:start + batch_size]
        batch = tensors.batch(rows)
        generator = batch_generator(base_seed, b, device)
        noise = torch.randn((len(rows), ext.pool_candidates, model.fut_len, 2), generator=generator, device=device)
        noise = noise[:, :num_samples].contiguous()
        guidance = None
        if step_size > 0:
            step = cfg.selection.min_heading_step_m
            geo = forecast_geometry(torch.from_numpy(forecast[rows]).to(device), batch, step)
            guidance = RiskGuidance(geo.paths, geo.yaw, geo.size, geo.mask, batch["ego_size"],
                                    ext.guidance_margin_m, step_size, step, ext.guidance_smooth_sigma)
        out.append(ddim_sample(model, batch, num_samples, num_steps, guidance=guidance, amp=amp, noise=noise,
                               spacing_power=power).cpu().numpy())
    pool = np.concatenate(out).astype(np.float32)
    if not np.isfinite(pool).all():
        raise RuntimeError("non-finite candidates")
    return pool


def min_ade(pool: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(pool - target[:, None], axis=-1).mean(-1).min(-1).mean())


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Generate the DDIM candidate pools for the extended study, for one trained seed (GPU).'))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", choices=["auto", "on", "off"], default=None)
    parser.add_argument("--max_scenes", type=int, default=0, help="smoke tests: use this many scenes per split")
    parser.add_argument("--step_sweep", action="store_true", help="also sample the step-count sweep (test)")
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    ext = cfg.extended
    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pool_dir = paths.output_dir / "pools"
    pool_dir.mkdir(parents=True, exist_ok=True)
    diffusion = load_model(paths.checkpoints_dir / f"diffusion_seed{args.seed}" / "best.pt", device)
    gru = load_model(paths.checkpoints_dir / f"gru_seed{args.seed}" / "best.pt", device)
    base_seed = cfg.evaluation.candidate_seed + args.seed
    data = {s: subset_split(load_split(paths.processed_dir, s), args.max_scenes) for s in ("val", "test")}
    tensors = {s: WindowTensors(d, device) for s, d in data.items()}
    name = lambda split, kind: pool_dir / f"seed{args.seed}_{split}_{kind}.npy"
    steps, pool_k, k = ext.sampler_steps, ext.pool_candidates, ext.num_candidates
    info: dict = {"seed": args.seed, "device": str(device), "scenes": {s: len(d) for s, d in data.items()},
                  "sampler_steps": steps, "pool_candidates": pool_k, "num_candidates": k, "timings": {}}

    def timed(key: str, fn):
        sync(device)
        tic = time.perf_counter()
        value = fn()
        sync(device)
        seconds = time.perf_counter() - tic
        split = "val" if key.startswith("val") else "test"
        info["timings"][key] = {"seconds": seconds, "ms_per_scene": 1000 * seconds / len(data[split])}
        log(f"seed {args.seed} {key}: {format_seconds(seconds)}")
        return value

    forecasts = {}
    for split in ("val", "test"):
        forecasts[split] = forecast_neighbours(gru, tensors[split], 1024).astype(np.float32)
        np.save(name(split, "gru"), forecasts[split])

    val_n = len(data["val"])
    tune_index = np.unique(np.linspace(0, val_n - 1, min(ext.spacing_tune_scenes, val_n)).round().astype(int))
    target = data["val"].arrays["ego_fut"][tune_index]
    spacing = []
    for power in ext.spacing_powers:
        pool = sample_pool(diffusion, tensors["val"], 8, steps, cfg, base_seed + 999, False, power, index=tune_index)
        spacing.append({"power": power, "val_min_ade_8": min_ade(pool, target)})
        log(f"seed {args.seed} spacing power {power}: val-subset minADE_8 {spacing[-1]['val_min_ade_8']:.4f}")
    power = min(spacing, key=lambda row: row["val_min_ade_8"])["power"]
    info["spacing"] = {"table": spacing, "chosen_power": power, "tune_scenes": int(len(tune_index))}

    mode = args.amp or ext.amp
    amp = False
    if device.type == "cuda" and mode != "off":
        if mode == "on":
            amp, check = True, {"reason": "forced"}
        else:
            index = np.arange(min(128, val_n))
            full = sample_pool(diffusion, tensors["val"], 8, steps, cfg, base_seed, False, power, index=index)
            half = sample_pool(diffusion, tensors["val"], 8, steps, cfg, base_seed, True, power, index=index)
            diff = float(np.linalg.norm(full - half, axis=-1).mean())
            amp = diff < ext.amp_tolerance_m
            check = {"mean_abs_diff_m": diff, "tolerance_m": ext.amp_tolerance_m}
    else:
        check = {"reason": "cpu" if device.type != "cuda" else "disabled"}
    info["amp_check"] = {"amp": amp, **check}
    log(f"seed {args.seed}: fp16 sampling {'on' if amp else 'off'} ({info['amp_check']})")

    for split in ("val", "test"):
        pool = timed(f"{split}_main", lambda: sample_pool(diffusion, tensors[split], pool_k, steps, cfg, base_seed,
                                                          amp, power))
        np.save(name(split, "main"), pool)

    info["guidance_step_sizes"] = list(ext.guidance_step_sizes)
    for i, eta in enumerate(ext.guidance_step_sizes):
        for split in ("val", "test"):
            pool = timed(f"{split}_guided{i}", lambda: sample_pool(diffusion, tensors[split], k, steps, cfg, base_seed,
                                                                   amp, power, forecasts[split], eta))
            np.save(name(split, f"guided{i}"), pool)

    if args.step_sweep:
        for s in ext.step_sweep:
            pool = timed(f"test_steps{s}", lambda: sample_pool(diffusion, tensors["test"], 8, s, cfg, base_seed, amp,
                                                               power))
            np.save(name("test", f"steps{s}"), pool)
    save_json(info, pool_dir / f"seed{args.seed}_pools_info.json")
    log(f"seed {args.seed}: pools written to {pool_dir}")


if __name__ == "__main__":
    main()
