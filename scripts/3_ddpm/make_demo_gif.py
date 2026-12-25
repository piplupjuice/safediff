from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.evaluation import METHODS, SCENARIO_KINDS, outcomes, score_pool, select
from src.inference import cache_path, load_model, sample_scene_with_intermediates
from src.maps import MapStore
from src.models.constant_velocity import neighbour_cv_forecast
from src.selection import CostWeights, forward_progress, mean_squared_jerk, risk_from_clearance
from src.utils import load_json, log, select_device
from src.visualize import Scene, render_pipeline_gif

KEEP_STEPS = [100, 90, 80, 70, 60, 50, 40, 30, 22, 15, 10, 6, 3, 1, 0]


def choose_scene(test, picks: dict, kind: str | None, seed: int) -> int:
    a = test.arrays
    differs = (picks["pick_safediff"] != picks["pick_medoid"]) & (picks["pick_safediff"] != picks["pick_geometric_cv"])
    eligible = differs & a["is_moving"] & (a["nbr_valid"].sum(1) >= 3)
    if kind:
        eligible &= np.array([kind in name for name in test.location_names])
    if not eligible.any():
        eligible = a["is_moving"] & (a["nbr_valid"].sum(1) >= 1)
    return int(np.random.default_rng(seed).choice(np.flatnonzero(eligible)))


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Make outputs/safediff_how_it_works.gif showing the SafeDiff pipeline on one test scene.'))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", type=int, default=None, help="test-scene index (default: seeded random choice)")
    parser.add_argument("--kind", default="Roundabout", choices=[*SCENARIO_KINDS, ""],
                        help="preferred scenario type")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    device = select_device(args.device)
    stats = load_stats(paths.processed_dir)
    test = load_split(paths.processed_dir, "test")
    params = load_json(paths.tables_dir / "tuned_parameters.json")[str(args.seed)]
    with np.load(paths.cache_dir / f"seed{args.seed}_test_picks.npz") as f:
        picks = {k: f[k] for k in f.files}
    scene = args.scene if args.scene is not None else choose_scene(test, picks, args.kind, cfg.seed)

    diffusion = load_model(paths.checkpoints_dir / f"diffusion_seed{args.seed}" / "best.pt", device)
    tensors = WindowTensors(test, device)
    candidates, intermediates = sample_scene_with_intermediates(
        diffusion, tensors, scene, cfg.selection.num_candidates, cfg.evaluation.sampling_batch_size,
        cfg.evaluation.candidate_seed + args.seed, KEEP_STEPS)
    with np.load(cache_path(paths.cache_dir, args.seed, "test")) as cache:
        cached, gru = cache["candidates"][scene], cache["gru_forecast"][scene]
    mismatch = float(np.abs(candidates - cached).max())
    log(f"Scene {scene} ({test.location_names[scene]}): regenerated vs cached candidates max |diff| = {mismatch:.2e} m")
    if mismatch > 1e-2:
        log("Regenerated candidates differ from the cache (different device?); the GIF scores the regenerated ones.")

    one = test.subset(np.array([scene]))
    pool = score_pool(one, candidates[None].astype(np.float32), gru[None], cfg, torch.device("cpu"))
    penalty, d_eval = cfg.selection.overlap_penalty, cfg.evaluation.d_safe_eval_m
    chosen = {m: int(select(pool, m, params.get(m, {}), stats, penalty)[0]) for m in METHODS}
    min_sep = {m: float(outcomes(pool, torch.tensor([chosen[m]]), d_eval)["min_sep_recorded"][0]) for m in METHODS}

    w = CostWeights(**params["safediff"])
    cands_t = torch.from_numpy(candidates[None].astype(np.float32))
    risk = risk_from_clearance(pool.clear_gru, w.risk_margin_m, penalty)[0].numpy()
    smooth = mean_squared_jerk(cands_t, torch.from_numpy(one.arrays["ego_hist"][..., :2]), cfg.data.dt)[0].numpy()
    progress = forward_progress(cands_t)[0].numpy()
    terms = {"R_w": w.lambda_R * risk, "S_w": w.lambda_S * smooth / stats["jerk_ref"],
             "P_w": w.lambda_P * progress / stats["progress_ref"]}
    terms["J"] = terms["R_w"] + terms["S_w"] - terms["P_w"]
    assert int(np.argmin(terms["J"])) == chosen["safediff"], "bar chart and selection disagree"

    batch = WindowTensors(one, torch.device("cpu")).batch(slice(0, 1))
    demo = {"scene": Scene.from_split(test, scene), "intermediates": intermediates, "candidates": candidates,
            "gru": gru, "cv": neighbour_cv_forecast(batch, cfg.data.fut_len, cfg.data.dt)[0].numpy(),
            "terms": terms, "picks": chosen, "min_sep": min_sep,
            "caption": f"{test.location_names[scene].replace('_', ' ')} - test scene {scene}"}
    output = paths.output_dir / "safediff_how_it_works.gif"
    frames = render_pipeline_gif(demo, MapStore(paths.raw_dir).lines(demo["scene"].location), output, paths.synthetic)
    log(f"Wrote {output} ({frames} frames, {output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
