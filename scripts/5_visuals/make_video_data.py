from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from make_visuals import EXT, MAIN, ddim_trace, ddpm_trace, rnd, scene_json
from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.evaluation import Selector, score_pool
from src.inference import load_model
from src.maps import MapStore
from src.sampling import smooth_paths, smoothing_matrix
from src.selection import risk_from_clearance
from src.utils import log
from src.visualize import Scene

OUT = ROOT / "scripts" / "5_visuals" / "video" / "pikachu_data.js"


def part(pool, picks: dict, cost: np.ndarray, states: np.ndarray, cands: np.ndarray, gru: np.ndarray, valid,
         radius: np.ndarray) -> dict:
    gaps = pool.clear_rec[0].numpy()
    return {"states": rnd(states, 2), "cands": rnd(cands), "gru": rnd(gru[valid]), "radius": rnd(radius),
            "fcGap": rnd(pool.clear_gru[0].amin(-1).numpy()), "cost": rnd(cost, 4),
            "picks": picks, "gapT": {k: rnd(np.minimum(gaps[i], 99)) for k, i in picks.items()}}


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Data for the Pikachu car video: one test scene planned with DDPM + SafeDiff and DDIM + SafeDiff-CP.'))
    parser.add_argument("--seeds", type=int, default=60, help="DDPM noise seeds to try")
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    cpu = torch.device("cpu")
    torch.set_grad_enabled(False)
    test, stats = load_split(paths.processed_dir, "test"), load_stats(paths.processed_dir)
    maps = MapStore(paths.raw_dir)
    ext = pickle.load(open(EXT / "extended" / "seed0.pkl", "rb"))
    p_cp = ext["params"]["safediff_cp"]
    p_main = json.loads((MAIN / "tables" / "tuned_parameters.json").read_text())["0"]["safediff"]
    power = ext["pools_info"]["spacing"]["chosen_power"]
    radii = {a: torch.from_numpy(np.asarray(r)).float() for a, r in ext["conformal"]["radii"].items()}
    matrix = smoothing_matrix(cfg.data.fut_len, ext["smoothing"]["window"], cfg.extended.smoothing_polyorder)
    penalty = cfg.selection.overlap_penalty
    selector = Selector(stats, penalty, radii)
    diffusion = load_model(MAIN / "checkpoints" / "diffusion_seed0" / "best.pt", cpu)
    gru_model = load_model(MAIN / "checkpoints" / "gru_seed0" / "best.pt", cpu)

    index = json.loads((ROOT / "results" / "4_visuals" / "3_interactive" / "viz_data.json").read_text())["story"]["index"]
    sub = test.subset(np.array([index]))
    batch = WindowTensors(sub, cpu).batch(slice(0, 1))
    hist = batch["ego_hist"][..., :2]
    scene = Scene.from_split(test, index)
    gru = gru_model(batch).float()
    zero = np.zeros(cfg.data.fut_len)

    noise = torch.randn((16, cfg.data.fut_len, 2), generator=torch.Generator().manual_seed(index))
    states = ddim_trace(diffusion, batch, noise, power)
    smooth = smooth_paths(torch.from_numpy(states[-1])[None], hist, matrix)
    pool = score_pool(sub, smooth.numpy(), gru.numpy(), cfg, cpu)
    picks = {"medoid": int(selector(pool, "medoid", {})[0]), "ours": int(selector(pool, "safediff_cp", p_cp)[0])}
    cost = p_cp["lambda_R"] * risk_from_clearance(pool.clear_gru - radii[p_cp["alpha"]], p_cp["risk_margin_m"], penalty)
    ddim = part(pool, picks, cost[0].numpy(), states, smooth[0].numpy(), gru[0].numpy(), scene.nbr_valid,
                radii[p_cp["alpha"]].numpy())
    ddim.update({"margin": p_cp["risk_margin_m"], "alpha": p_cp["alpha"]})
    log(f"DDIM: medoid {picks['medoid']} min gap {min(ddim['gapT']['medoid']):.2f} m, "
        f"SafeDiff-CP {picks['ours']} {min(ddim['gapT']['ours']):.2f} m")

    ddpm = None
    for j in range(args.seeds):
        seed = index + 1000 * j
        noise = torch.randn((8, cfg.data.fut_len, 2), generator=torch.Generator().manual_seed(seed))
        states = ddpm_trace(diffusion, batch, noise, seed)
        raw = states[-1]
        pool = score_pool(sub, raw[None], gru.numpy(), cfg, cpu)
        picks = {"medoid": int(selector(pool, "medoid", {})[0]), "ours": int(selector(pool, "safediff", p_main)[0])}
        gaps = pool.clear_rec[0].numpy()
        g_med, g_ours = gaps[picks["medoid"]].min(), gaps[picks["ours"]].min()
        log(f"DDPM seed {seed}: medoid {g_med:.2f} m, SafeDiff {g_ours:.2f} m")
        if g_med < 1.0 and g_ours >= 1.5:
            cost = p_main["lambda_R"] * risk_from_clearance(pool.clear_gru, p_main["risk_margin_m"], penalty)
            ddpm = part(pool, picks, cost[0].numpy(), states, raw, gru[0].numpy(), scene.nbr_valid, zero)
            ddpm.update({"margin": p_main["risk_margin_m"], "seed": seed})
            break
    if ddpm is None:
        raise RuntimeError("no DDPM seed with differing picks; raise --seeds")

    main_tab = pd.read_csv(MAIN / "tables" / "main_results.csv")
    ext_tab = pd.read_csv(EXT / "extended" / "tables" / "main_results.csv").groupby("method").mean(numeric_only=True)
    lat = pd.read_csv(EXT / "extended" / "tables" / "latency.csv").set_index("stage")["median_ms"]
    base = scene_json(scene, maps.lines(scene.location))
    main_mean = main_tab.groupby("method").mean(numeric_only=True)
    base.update({"index": index, "ddpm": ddpm, "ddim": ddim, "testScenes": int(len(test)),
                 "main": {m: {"risk": float(main_mean.loc[m, "proxy_risk"]), "overlap": float(main_mean.loc[m, "overlap"])}
                          for m in ("medoid", "safediff", "recorded_ego", "geometric_cv")},
                 "ext": {m: {"risk": float(ext_tab.loc[m, "proxy_risk"]), "overlap": float(ext_tab.loc[m, "overlap"])}
                         for m in ("medoid", "safediff_cp", "recorded_ego", "geometric_cv")},
                 "latency": {"ddpm": float(lat["DDPM-100, K=8 (original)"]),
                             "ddim": float(lat["SafeDiff-CP end-to-end (DDIM-10)"])}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.PIKACHU_DATA = " + json.dumps(base, separators=(",", ":")) + ";\n", encoding="utf-8")
    log(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
