from __future__ import annotations

import argparse
import itertools
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.conformal import agent_errors, empirical_coverage, fit_conformal
from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats, subset_split
from src.evaluation import ScoredPool, Selector, outcomes, score_pool
from src.metrics import bootstrap_mean_ci, diversity, min_of_k_errors, paired_bootstrap_ci
from src.reactive import IDMParams, simulate_reactive
from src.sampling import smooth_paths, smoothing_matrix
from src.selection import ForecastGeometry, clearance_over_time, mean_abs_jerk, pairwise_gaps
from src.utils import load_json, log, select_device

POOL_FIELDS = ("candidates", "clear_rec", "clear_cv", "clear_gru", "ttc_cv", "sq_jerk", "abs_jerk", "progress",
               "ade", "fde")
TUNED = ("geometric_cv", "cost_cv", "safediff", "safediff_cp")
MAIN_METHODS = ("medoid", "geometric_cv", "cost_cv", "safediff", "safediff_cp", "guided", "guided_cp", "oracle")
PAIRED_BASELINES = ("medoid", "geometric_cv", "cost_cv", "safediff", "guided")
PAIRED_METRICS = ("proxy_risk", "reactive_risk", "progress", "abs_jerk", "ade")


def prefix(pool: ScoredPool, k: int) -> ScoredPool:
    return ScoredPool(**{f: getattr(pool, f)[:, :k] for f in POOL_FIELDS}, reference=pool.reference,
                      location=pool.location, is_moving=pool.is_moving)


def method_grid(method: str, cfg) -> list[dict]:
    sel = cfg.selection
    if method == "geometric_cv":
        return [{"d_min_m": d, "ttc_s": t} for d, t in itertools.product(sel.geometric.d_min_grid_m,
                                                                           sel.geometric.ttc_grid_s)]
    g = sel.cost_grid
    cost = [{"lambda_R": r, "lambda_S": s, "lambda_P": p, "risk_margin_m": m}
            for r, s, p, m in itertools.product(g.lambda_R, g.lambda_S, g.lambda_P, g.risk_margin_m)]
    if method == "safediff_cp":
        return [{**p, "alpha": a} for p in cost for a in cfg.extended.conformal_select_alphas]
    return cost


def quick_stats(pool: ScoredPool, index: torch.Tensor, min_rec: torch.Tensor, d: float) -> tuple[float, float, float]:
    rows = torch.arange(len(index))
    return (float((min_rec[rows, index] < d).float().mean()), float(pool.abs_jerk[rows, index].mean()),
            float(pool.progress[rows, index].mean()))


def tune(pool: ScoredPool, method: str, selector: Selector, cfg, d: float) -> tuple[dict, list[dict]]:
    min_rec = pool.clear_rec.amin(-1)
    memo: dict = {}
    floor = cfg.selection.progress_floor * quick_stats(pool, selector(pool, "medoid", {}, memo), min_rec, d)[2]
    table, best, best_key = [], None, None
    for params in method_grid(method, cfg):
        risk, jerk, progress = quick_stats(pool, selector(pool, method, params, memo), min_rec, d)
        feasible = progress >= floor
        table.append({**params, "proxy_risk": risk, "abs_jerk": jerk, "progress": progress, "feasible": feasible})
        key = (0 if feasible else 1, risk if feasible else -progress, jerk, -progress)
        if best_key is None or key < best_key:
            best, best_key = params, key
    return best, table


@torch.no_grad()
def reactive_outcomes(plans: torch.Tensor, tensors: WindowTensors, cfg, params: IDMParams, d: float,
                      chunk: int = 1024) -> dict[str, np.ndarray]:
    step, dt = cfg.selection.min_heading_step_m, cfg.data.dt
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("reactive_risk", "reactive_overlap", "hard_brake",
                                                          "affected", "nbr_deviation")}
    for start in range(0, len(tensors), chunk):
        index = slice(start, min(start + chunk, len(tensors)))
        batch = tensors.batch(index)
        plan = plans[index].to(tensors.device)
        sim = simulate_reactive(plan, batch, dt, params)
        geo = ForecastGeometry(sim["paths"], sim["yaw"], batch["nbr_size"], sim["mask"])
        min_gap = clearance_over_time(pairwise_gaps(plan[:, None], batch["ego_size"], geo, step))[:, 0].amin(-1)
        error = torch.linalg.norm(sim["paths"] - batch["nbr_fut"], dim=-1)
        maskf = sim["mask"].float()
        deviation = (error * maskf).sum((1, 2)) / maskf.sum((1, 2)).clamp_min(1)
        deviation = torch.where(maskf.sum((1, 2)) > 0, deviation, torch.full_like(deviation, float("nan")))
        parts["reactive_risk"].append((min_gap < d).float().cpu().numpy())
        parts["reactive_overlap"].append((min_gap <= 0).float().cpu().numpy())
        parts["hard_brake"].append(sim["hard_brake"].float().cpu().numpy())
        parts["affected"].append(sim["affected"].float().cpu().numpy())
        parts["nbr_deviation"].append(deviation.cpu().numpy())
    return {k: np.concatenate(v) for k, v in parts.items()}


def chosen_paths(pool: ScoredPool, index: torch.Tensor) -> torch.Tensor:
    return pool.candidates[torch.arange(len(index)), index]


def generation_metrics(cands: np.ndarray, data, dt: float) -> dict[str, float]:
    c = torch.from_numpy(cands)
    target = torch.from_numpy(data.arrays["ego_fut"])
    hist = torch.from_numpy(data.arrays["ego_hist"][..., :2])
    errors = min_of_k_errors(c, target)
    return {"min_ade": float(errors["min_ade"].mean()), "min_fde": float(errors["min_fde"].mean()),
            "mean_ade": float(errors["mean_ade"].mean()), "diversity": float(diversity(c).mean()),
            "abs_jerk": float(mean_abs_jerk(c, hist, dt).mean())}


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Extended evaluation for one seed: smoothing, conformal, K sweep, guidance, reactive sim.'))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_scenes", type=int, default=0, help="must match generate_pools.py")
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    ext, ev = cfg.extended, cfg.evaluation
    device = select_device(args.device)
    seed, d_eval, dt = args.seed, ev.d_safe_eval_m, cfg.data.dt
    penalty, samples, k_main = cfg.selection.overlap_penalty, ev.bootstrap_samples, ext.num_candidates
    stats = load_stats(paths.processed_dir)
    data = {s: subset_split(load_split(paths.processed_dir, s), args.max_scenes) for s in ("val", "test")}
    pool_dir = paths.output_dir / "pools"
    info = load_json(pool_dir / f"seed{seed}_pools_info.json")
    load = lambda split, kind: np.load(pool_dir / f"seed{seed}_{split}_{kind}.npy")
    gru = {s: load(s, "gru") for s in data}
    hist = {s: torch.from_numpy(data[s].arrays["ego_hist"][..., :2]) for s in data}
    tic = time.perf_counter()
    result: dict = {"seed": seed, "pools_info": info, "scenes": {s: len(d) for s, d in data.items()}}

    raw_main = {s: load(s, "main") for s in data}
    fut_val = torch.from_numpy(data["val"].arrays["ego_fut"])
    rows = []
    for window in ext.smoothing_windows:
        matrix = smoothing_matrix(cfg.data.fut_len, window, ext.smoothing_polyorder)
        smoothed = smooth_paths(torch.from_numpy(raw_main["val"][:, :k_main]), hist["val"], matrix)
        rows.append({"window": window, "val_min_ade": float(min_of_k_errors(smoothed, fut_val)["min_ade"].mean()),
                     "val_abs_jerk": float(mean_abs_jerk(smoothed, hist["val"], dt).mean())})
    limit = rows[0]["val_min_ade"] * (1 + ext.smoothing_max_minade_increase)
    window = min((r for r in rows if r["val_min_ade"] <= limit), key=lambda r: r["val_abs_jerk"])["window"]
    matrix = smoothing_matrix(cfg.data.fut_len, window, ext.smoothing_polyorder)
    smooth = lambda arr, split: smooth_paths(torch.from_numpy(arr), hist[split], matrix).numpy()
    result["smoothing"] = {"table": rows, "window": window}
    log(f"seed {seed}: smoothing window {window} (val jerk {rows[0]['val_abs_jerk']:.1f} -> "
        f"{next(r for r in rows if r['window'] == window)['val_abs_jerk']:.1f} m/s^3)")

    main = {s: smooth(raw_main[s], s) for s in data}
    result["generation_main"] = {"raw": generation_metrics(raw_main["test"][:, :k_main], data["test"], dt),
                                 "smoothed": generation_metrics(main["test"][:, :k_main], data["test"], dt)}
    del raw_main

    pools = {s: score_pool(data[s], main[s], gru[s], cfg, device) for s in data}
    log(f"seed {seed}: scored main pools ({time.perf_counter() - tic:.0f} s)")

    cpu = torch.device("cpu")
    full = {s: WindowTensors(data[s], cpu).batch(slice(0, len(data[s]))) for s in data}
    err_val, scene_val = agent_errors(torch.from_numpy(gru["val"]), full["val"])
    err_test, _ = agent_errors(torch.from_numpy(gru["test"]), full["test"])
    alphas = sorted({*ext.conformal_alphas, *ext.conformal_select_alphas})
    conformal = fit_conformal(err_val, data["val"].arrays["recording_idx"][scene_val], alphas)
    radii = {a: torch.from_numpy(conformal.radii(a)).float() for a in alphas}
    result["conformal"] = {"sigma": conformal.sigma, "quantiles": conformal.quantiles, "n_scale": conformal.n_scale,
                           "n_calibration": conformal.n_calibration, "n_test_agents": int(len(err_test)),
                           "coverage": {a: empirical_coverage(conformal, err_test, a) for a in ext.conformal_alphas},
                           "radii": {a: conformal.radii(a) for a in alphas}}
    selector = Selector(stats, penalty, radii)

    sweep, tuned_k = [], {}
    for k in ext.k_sweep:
        pv, pt = prefix(pools["val"], k), prefix(pools["test"], k)
        params = {m: tune(pv, m, selector, cfg, d_eval)[0] for m in TUNED}
        params["oracle"] = params["safediff"]
        tuned_k[k] = params
        for method in ("medoid", *TUNED, "oracle"):
            out = outcomes(pt, selector(pt, method, params.get(method, {})), d_eval)
            sweep.append({"seed": seed, "K": k, "method": method, "proxy_risk": float(out["proxy_risk"].mean()),
                          "progress": float(out["progress"].mean()), "ade": float(out["ade"].mean())})
        log(f"seed {seed}: K={k} " + ", ".join(f"{r['method']}={100 * r['proxy_risk']:.2f}%"
                                               for r in sweep if r["K"] == k))
    result["k_sweep"], result["params_by_k"] = sweep, tuned_k
    params = tuned_k[k_main]
    pv, pt = prefix(pools["val"], k_main), prefix(pools["test"], k_main)

    medoid_val = selector(pv, "medoid", {})
    base_val = quick_stats(pv, medoid_val, pv.clear_rec.amin(-1), d_eval)
    base_min_ade = float(pv.ade.amin(-1).mean())
    guided_pools, curve = {}, []
    for i, eta in enumerate(info["guidance_step_sizes"]):
        gp = {s: score_pool(data[s], smooth(load(s, f"guided{i}"), s), gru[s], cfg, device) for s in data}
        guided_pools[i] = gp
        row = {"seed": seed, "step_size": eta}
        for split, pool in gp.items():
            pick = selector(pool, "medoid", {})
            out = outcomes(pool, pick, d_eval)
            row.update({f"{split}_proxy_risk": float(out["proxy_risk"].mean()),
                        f"{split}_progress": float(out["progress"].mean()), f"{split}_ade": float(out["ade"].mean()),
                        f"{split}_abs_jerk": float(out["abs_jerk"].mean()),
                        f"{split}_min_ade": float(pool.ade.amin(-1).mean())})
        row["feasible"] = (row["val_progress"] >= cfg.selection.progress_floor * base_val[2]
                           and row["val_min_ade"] <= ext.guidance_max_minade_ratio * base_min_ade)
        curve.append(row)
    unguided = outcomes(pt, selector(pt, "medoid", {}), d_eval)
    curve.insert(0, {"seed": seed, "step_size": 0.0, "val_proxy_risk": base_val[0], "val_progress": base_val[2],
                     "val_min_ade": base_min_ade, "test_proxy_risk": float(unguided["proxy_risk"].mean()),
                     "test_progress": float(unguided["progress"].mean()), "test_ade": float(unguided["ade"].mean()),
                     "test_abs_jerk": float(unguided["abs_jerk"].mean()),
                     "test_min_ade": float(pt.ade.amin(-1).mean()), "feasible": True})
    feasible = [r for r in curve[1:] if r["feasible"]]
    chosen = (min(feasible, key=lambda r: r["val_proxy_risk"]) if feasible
              else min(curve[1:], key=lambda r: r["val_min_ade"]))
    g_index = info["guidance_step_sizes"].index(chosen["step_size"])
    gval, gtest = guided_pools[g_index]["val"], guided_pools[g_index]["test"]
    params["guided_cp"] = tune(gval, "safediff_cp", selector, cfg, d_eval)[0]
    result["guidance"] = {"curve": curve, "chosen_step_size": chosen["step_size"],
                          "any_feasible": bool(feasible)}
    log(f"seed {seed}: guidance step size {chosen['step_size']} (feasible: {bool(feasible)})")

    picks = {m: selector(pt, m, params.get(m, {})) for m in ("medoid", *TUNED, "oracle")}
    picks["guided"] = selector(gtest, "medoid", {})
    picks["guided_cp"] = selector(gtest, "safediff_cp", params["guided_cp"])
    pool_of = {m: (gtest if m.startswith("guided") else pt) for m in MAIN_METHODS}
    test_tensors = WindowTensors(data["test"], device)
    idm = IDMParams.from_config(ext.reactive)
    per_scene = {}
    for m in MAIN_METHODS:
        out = outcomes(pool_of[m], picks[m], d_eval)
        out.update(reactive_outcomes(chosen_paths(pool_of[m], picks[m]), test_tensors, cfg, idm, d_eval))
        per_scene[m] = out
    recorded = outcomes(pt, None, d_eval)
    recorded.update(reactive_outcomes(torch.from_numpy(data["test"].arrays["ego_fut"]), test_tensors, cfg, idm, d_eval))
    per_scene["recorded_ego"] = recorded
    log(f"seed {seed}: reactive re-simulation done ({time.perf_counter() - tic:.0f} s)")

    keys = ("proxy_risk", "overlap", "reactive_risk", "reactive_overlap", "hard_brake", "affected", "nbr_deviation",
            "min_sep_recorded", "abs_jerk", "progress", "ade", "fde")
    summary = {}
    for m, out in per_scene.items():
        summary[m] = {}
        for key in keys:
            mean, low, high = bootstrap_mean_ci(np.asarray(out[key], dtype=float), samples, seed)
            summary[m].update({key: mean, f"{key}_lo": low, f"{key}_hi": high})
    paired = []
    for base in PAIRED_BASELINES:
        for metric in PAIRED_METRICS:
            mean, low, high = paired_bootstrap_ci(per_scene["safediff_cp"][metric], per_scene[base][metric], samples,
                                                  seed)
            paired.append({"seed": seed, "baseline": base, "metric": metric, "diff": mean, "lo": low, "hi": high})
    locations = data["test"].location_names
    per_location = [{"seed": seed, "location": loc, "method": m, "scenes": int((locations == loc).sum()),
                     "proxy_risk": float(per_scene[m]["proxy_risk"][locations == loc].mean()),
                     "reactive_risk": float(per_scene[m]["reactive_risk"][locations == loc].mean())}
                    for loc in np.unique(locations) for m in (*MAIN_METHODS, "recorded_ego")]
    result.update({"params": params, "summary": summary, "paired": paired, "per_location": per_location,
                   "per_scene": {m: {k: np.asarray(v, dtype=np.float32) for k, v in out.items()
                                     if k in ("proxy_risk", "reactive_risk", "progress", "abs_jerk")}
                                 for m, out in per_scene.items()}})
    log(f"seed {seed} test proxy risk: " + ", ".join(f"{m}={100 * summary[m]['proxy_risk']:.2f}%"
                                                     for m in (*MAIN_METHODS, "recorded_ego")))
    log(f"seed {seed} test reactive risk: " + ", ".join(f"{m}={100 * summary[m]['reactive_risk']:.2f}%"
                                                        for m in (*MAIN_METHODS, "recorded_ego")))

    sensitivity = []
    for d in ev.d_safe_sensitivity_m:
        tuned = params if d == d_eval else {m: tune(pv, m, selector, cfg, d)[0] for m in TUNED}
        for m in ("medoid", *TUNED):
            out = outcomes(pt, selector(pt, m, tuned.get(m, {})), d)
            sensitivity.append({"seed": seed, "d_safe_m": d, "method": m, "proxy_risk": float(out["proxy_risk"].mean())})
        sensitivity.append({"seed": seed, "d_safe_m": d, "method": "recorded_ego",
                            "proxy_risk": float(outcomes(pt, None, d)["proxy_risk"].mean())})
    result["sensitivity"] = sensitivity

    steps_rows = []
    sources = {f"DDIM-{s}": pool_dir / f"seed{seed}_test_steps{s}.npy" for s in ext.step_sweep}
    sources[f"DDIM-{ext.sampler_steps}"] = "main"
    ddpm = paths.output_dir / "cache_ddpm" / f"seed{seed}_test.npz"
    if ddpm.is_file() and args.max_scenes <= 0:
        sources["DDPM-100 (original)"] = ddpm
    p8 = tuned_k.get(8)
    for label, source in sources.items():
        if source == "main":
            raw = load("test", "main")[:, :8]
        elif isinstance(source, Path) and source.suffix == ".npz":
            with np.load(source) as cache:
                raw = cache["candidates"][:, :8]
        elif isinstance(source, Path) and source.is_file():
            raw = np.load(source)
        else:
            continue
        smoothed = smooth(raw, "test")
        row = {"seed": seed, "sampler": label, **{f"raw_{k}": v for k, v in generation_metrics(raw, data["test"], dt).items()},
               **{f"smoothed_{k}": v for k, v in generation_metrics(smoothed, data["test"], dt).items()}}
        if p8 is not None:
            pool8 = score_pool(data["test"], smoothed, gru["test"], cfg, device)
            for m in ("medoid", "safediff_cp"):
                row[f"{m}_proxy_risk"] = float(outcomes(pool8, selector(pool8, m, p8.get(m, {})), d_eval)["proxy_risk"].mean())
        steps_rows.append(row)
    result["step_sweep"] = steps_rows

    out_dir = paths.output_dir / "extended"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"seed{seed}_picks.npz", **{m: picks[m].numpy() for m in picks},
                        guided_step_size=chosen["step_size"])
    with open(out_dir / f"seed{seed}.pkl", "wb") as handle:
        pickle.dump(result, handle)
    log(f"seed {seed}: extended evaluation written ({time.perf_counter() - tic:.0f} s)")


if __name__ == "__main__":
    main()
