from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.evaluation import (METHOD_LABELS, METHODS, SCENARIO_KINDS, diffusion_quality, forecaster_quality, outcomes,
                            ranking_quality, score_pool, select, summarise, tune)
from src.inference import cache_path, load_model
from src.maps import MapStore
from src.metrics import paired_bootstrap_ci
from src.models.constant_velocity import neighbour_cv_forecast
from src.reporting import ci_text, mean_std, save_table
from src.selection import (CostWeights, clearance_over_time, forecast_geometry, forward_progress,
                           mean_squared_jerk, pairwise_gaps, risk_from_clearance, select_by_cost, select_geometric,
                           time_to_collision)
from src.utils import cuda_timer, environment_summary, load_json, log, save_json, select_device
from src.visualize import (Scene, plot_method_comparison, plot_per_location, plot_sensitivity,
                           plot_training_curves, plot_tradeoffs)

TUNABLE = ("geometric_cv", "cost_cv", "safediff")
SWEEPS = {"lambda_R": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
          "lambda_S": [0.0, 0.03, 0.1, 0.3, 1.0, 3.0],
          "lambda_P": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]}


def load_cache(cache_dir: Path, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(cache_path(cache_dir, seed, split)) as cache:
        return cache["candidates"], cache["gru_forecast"]


def evaluate_seed(seed: int, cfg, paths, stats: dict, data: dict, device: torch.device) -> dict:
    ev, penalty, samples = cfg.evaluation, cfg.selection.overlap_penalty, cfg.evaluation.bootstrap_samples
    caches = {split: load_cache(paths.cache_dir, seed, split) for split in ("val", "test")}
    pools = {split: score_pool(data[split], *caches[split], cfg, device) for split in ("val", "test")}
    log(f"seed {seed}: scored val ({len(data['val'])}) and test ({len(data['test'])}) pools")
    out: dict = {"seed": seed, "pool_test": pools["test"], "caches": caches}
    out["diffusion"] = diffusion_quality(data["test"], caches["test"][0], cfg)
    out["forecaster"] = forecaster_quality(data["test"], caches["test"][1], cfg)
    out["ranking"] = ranking_quality(pools["test"], ev.interaction_radius_m)

    d_eval = ev.d_safe_eval_m
    params, grids = {}, {}
    for method in TUNABLE:
        params[method], grids[method] = tune(pools["val"], method, cfg, stats, d_eval)
    out["params"], out["grids"] = params, grids
    picks = {m: select(pools["test"], m, params.get(m, {}), stats, penalty) for m in METHODS}
    picks["oracle"] = select(pools["test"], "oracle", params["safediff"], stats, penalty)
    per_scene = {m: outcomes(pools["test"], picks[m], d_eval) for m in picks}
    per_scene["recorded_ego"] = outcomes(pools["test"], None, d_eval)
    out["picks"], out["per_scene"] = picks, per_scene
    out["summary"] = {m: summarise(v, samples, seed) for m, v in per_scene.items()}

    paired = []
    for base in ("medoid", "geometric_cv", "cost_cv"):
        for metric in ("proxy_risk", "min_sep_recorded", "progress", "abs_jerk"):
            mean, low, high = paired_bootstrap_ci(per_scene["safediff"][metric], per_scene[base][metric], samples, seed)
            paired.append({"seed": seed, "baseline": base, "metric": metric, "diff": mean, "lo": low, "hi": high})
    out["paired"] = paired

    rows = []
    locations = pools["test"].location
    for location in np.unique(locations):
        here = locations == location
        for method in METHODS:
            rows.append({"seed": seed, "location": location, "method": method, "scenes": int(here.sum()),
                         "proxy_risk": per_scene[method]["proxy_risk"][here].mean(),
                         "progress": per_scene[method]["progress"][here].mean()})
    out["per_location"] = rows

    ablation = []
    variants = {"full": {}, "no risk (lambda_R=0)": {"lambda_R": 0.0}, "no jerk (lambda_S=0)": {"lambda_S": 0.0},
                "no progress (lambda_P=0)": {"lambda_P": 0.0}}
    for name, change in variants.items():
        p = {**params["safediff"], **change}
        result = outcomes(pools["test"], select(pools["test"], "safediff", p, stats, penalty), d_eval)
        ablation.append({"seed": seed, "variant": name, **{k: float(np.nanmean(result[k])) for k in
                                                           ("proxy_risk", "min_sep_recorded", "abs_jerk", "progress")}})
    out["ablation"] = ablation

    curves = []
    for method, forecaster in (("cost_cv", "cv"), ("safediff", "gru")):
        for weight, values in SWEEPS.items():
            for value in values:
                p = {**params[method], weight: value}
                result = outcomes(pools["val"], select(pools["val"], method, p, stats, penalty), d_eval)
                curves.append({"seed": seed, "forecaster": forecaster, "swept": weight, "value": value,
                               "proxy_risk": result["proxy_risk"].mean(), "progress": result["progress"].mean(),
                               "abs_jerk": result["abs_jerk"].mean()})
    out["curves"] = curves

    sensitivity = []
    for d in ev.d_safe_sensitivity_m:
        tuned = params if d == d_eval else {m: tune(pools["val"], m, cfg, stats, d)[0] for m in TUNABLE}
        for method in METHODS:
            result = outcomes(pools["test"], select(pools["test"], method, tuned.get(method, {}), stats, penalty), d)
            sensitivity.append({"seed": seed, "d_safe_m": d, "method": method, "proxy_risk": result["proxy_risk"].mean()})
        sensitivity.append({"seed": seed, "d_safe_m": d, "method": "recorded_ego",
                            "proxy_risk": outcomes(pools["test"], None, d)["proxy_risk"].mean()})
    out["sensitivity"] = sensitivity
    np.savez_compressed(paths.cache_dir / f"seed{seed}_test_picks.npz",
                        **{f"pick_{m}": picks[m].numpy() for m in picks},
                        **{f"min_sep_{m}": per_scene[m]["min_sep_recorded"] for m in picks})
    return out


@torch.no_grad()
def measure_latency(cfg, paths, stats: dict, test, params: dict, device: torch.device) -> dict:
    diffusion = load_model(paths.checkpoints_dir / "diffusion_seed0" / "best.pt", device)
    gru = load_model(paths.checkpoints_dir / "gru_seed0" / "best.pt", device)
    n = min(cfg.evaluation.latency_scenes, len(test))
    tensors = WindowTensors(test.subset(np.arange(n)), device)
    step, dt, k = cfg.selection.min_heading_step_m, cfg.data.dt, cfg.selection.num_candidates
    weights = CostWeights(**params["safediff"])
    geo = params["geometric_cv"]
    times: dict[str, list[float]] = {"diffusion_sampling_k8": [], "gru_forecast": [], "safediff_scoring": [],
                                     "geometric_filter": [], "medoid": []}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(-5, n):
        batch = tensors.batch(slice(max(i, 0), max(i, 0) + 1))
        with cuda_timer(device) as t_diff:
            candidates, _ = diffusion.sample(batch, k)
        with cuda_timer(device) as t_gru:
            forecast = gru(batch)
        with cuda_timer(device) as t_sel:
            gaps = pairwise_gaps(candidates, batch["ego_size"], forecast_geometry(forecast, batch, step), step)
            risk = risk_from_clearance(clearance_over_time(gaps), weights.risk_margin_m, cfg.selection.overlap_penalty)
            select_by_cost(risk, mean_squared_jerk(candidates, batch["ego_hist"][..., :2], dt),
                           forward_progress(candidates), weights, stats["jerk_ref"], stats["progress_ref"])
        with cuda_timer(device) as t_geo:
            cv = forecast_geometry(neighbour_cv_forecast(batch, cfg.data.fut_len, dt), batch, step)
            gaps_cv = pairwise_gaps(candidates, batch["ego_size"], cv, step)
            select_geometric(clearance_over_time(gaps_cv).amin(-1), time_to_collision(gaps_cv, candidates, cv, dt),
                             forward_progress(candidates), geo["d_min_m"], geo["ttc_s"])
        with cuda_timer(device) as t_med:
            torch.linalg.norm(candidates[:, :, None] - candidates[:, None], dim=-1).mean(-1).sum(-1).argmin(-1)
        if i >= 0:
            for key, timer in zip(times, (t_diff, t_gru, t_sel, t_geo, t_med)):
                times[key].append(1000 * timer["seconds"])
    result = {key: {"median_ms": float(np.median(v)), "p95_ms": float(np.quantile(v, 0.95))} for key, v in times.items()}
    total = np.array(times["diffusion_sampling_k8"]) + np.array(times["gru_forecast"]) + np.array(times["safediff_scoring"])
    result["safediff_end_to_end"] = {"median_ms": float(np.median(total)), "p95_ms": float(np.quantile(total, 0.95))}
    result["scenes"] = n
    result["device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    result["peak_inference_memory_mb"] = (torch.cuda.max_memory_allocated(device) / 2 ** 20
                                          if device.type == "cuda" else None)
    return result


def build_examples(result: dict, test, cfg, mode: str, seed: int) -> list[dict]:
    picks, per_scene = result["picks"], result["per_scene"]
    candidates, gru = result["caches"]["test"]
    a = test.arrays
    rng = np.random.default_rng(seed)
    differs = ((picks["safediff"] != picks["medoid"]) & (picks["safediff"] != picks["geometric_cv"])).numpy()
    eligible = differs & a["is_moving"] & (a["nbr_valid"].sum(1) >= 2)
    if mode == "failure":
        eligible &= per_scene["safediff"]["min_sep_recorded"] < per_scene["geometric_cv"]["min_sep_recorded"]
    examples = []
    names = test.location_names
    for kind in SCENARIO_KINDS:
        options = np.flatnonzero(eligible & np.array([kind in n for n in names]))
        if len(options) == 0:
            continue
        i = int(rng.choice(options))
        tensors = WindowTensors(test.subset(np.array([i])), torch.device("cpu"))
        cv = neighbour_cv_forecast(tensors.batch(slice(0, 1)), cfg.data.fut_len, cfg.data.dt)[0].numpy()
        examples.append({"scene": Scene.from_split(test, i), "candidates": candidates[i], "gru": gru[i], "cv": cv,
                         "picks": {m: int(picks[m][i]) for m in METHODS},
                         "min_sep": {m: float(per_scene[m]["min_sep_recorded"][i]) for m in METHODS}})
    return examples


def aggregate(results: list[dict], cfg, paths, latency: dict) -> str:
    tables, seeds = paths.tables_dir, [r["seed"] for r in results]
    sections = []

    rows, pretty = [], []
    for r in results:
        q = r["diffusion"]
        moving = r["pool_test"].is_moving
        rows.append({"seed": r["seed"], **{k: float(np.mean(v)) for k, v in q.items()},
                     **{f"{k}_moving": float(np.mean(v[moving])) for k, v in q.items()}})
    frame = pd.DataFrame(rows)
    for label, key in (("minADE_8 (m)", "min_ade"), ("minFDE_8 (m)", "min_fde"), ("mean ADE over 8 (m)", "mean_ade"),
                       ("diversity (m)", "diversity"), ("constant-velocity ADE (m)", "cv_ade"),
                       ("constant-velocity FDE (m)", "cv_fde")):
        pretty.append({"metric": label, "all test scenes": mean_std(frame[key]),
                       "moving ego only": mean_std(frame[f"{key}_moving"])})
    sections.append(("Diffusion generator (test)", save_table(frame, pd.DataFrame(pretty), tables, "diffusion_quality")))

    rows = []
    for r in results:
        f = r["forecaster"]
        diff = paired_bootstrap_ci(f["per_scene_gru_ade"], f["per_scene_cv_ade"], cfg.evaluation.bootstrap_samples, r["seed"])
        rows.append({"seed": r["seed"], **{k: v for k, v in f.items() if not k.startswith("per_scene")},
                     "gru_minus_cv_scene_ade": diff[0], "diff_lo": diff[1], "diff_hi": diff[2]})
    frame = pd.DataFrame(rows)
    horizon_keys = [k for k in frame.columns if k.startswith("gru_error_")]
    pretty = [{"forecaster": name, "ADE (m)": mean_std(frame[f"{p}_ade"]), "FDE (m)": mean_std(frame[f"{p}_fde"]),
               **{f"error @ {k.split('_')[-1]} (m)": mean_std(frame[k.replace('gru', p)]) for k in horizon_keys}}
              for name, p in (("GRU world model", "gru"), ("Constant velocity", "cv"))]
    text = save_table(frame, pd.DataFrame(pretty), tables, "world_model_quality")
    text += "\n\nPer-scene ADE difference GRU − CV with paired 95% bootstrap CI: " + "; ".join(
        f"seed {int(row.seed)}: {ci_text(row.gru_minus_cv_scene_ade, row.diff_lo, row.diff_hi, digits=3)} m"
        for row in frame.itertuples())
    sections.append(("GRU world model vs constant velocity (test, neighbours)", text))

    rows = [{"seed": r["seed"], "method": m, **s} for r in results for m, s in r["summary"].items()]
    frame = pd.DataFrame(rows)
    pretty = []
    for method in (*METHODS, "recorded_ego", "oracle"):
        part = frame[frame.method == method]
        pretty.append({"method": METHOD_LABELS[method],
                       "proxy-risk rate (%) ↓": mean_std(part.proxy_risk, 100, 2),
                       "overlap rate (%) ↓": mean_std(part.overlap, 100, 2),
                       "min separation, recorded (m) ↑": mean_std(part.min_sep_recorded),
                       "mean |jerk| (m/s³) ↓": mean_std(part.abs_jerk),
                       "progress (m) ↑": mean_std(part.progress),
                       "ADE to recorded ego (m)": mean_std(part.ade) if method != "recorded_ego" else "0"})
    sections.append((f"Selection on identical candidate pools (test, d_safe = {cfg.evaluation.d_safe_eval_m} m)",
                     save_table(frame, pd.DataFrame(pretty), tables, "main_results")))

    frame = pd.DataFrame([row for r in results for row in r["paired"]])
    pretty = []
    for (base, metric), group in frame.groupby(["baseline", "metric"], sort=False):
        scale = 100 if metric == "proxy_risk" else 1
        cis = [ci_text(g.diff, g.lo, g.hi, scale) for g in group.itertuples()]
        significant = all((g.hi < 0) or (g.lo > 0) for g in group.itertuples())
        same_sign = len({np.sign(g.diff) for g in group.itertuples()}) == 1
        pretty.append({"SafeDiff minus": METHOD_LABELS[base], "metric": metric + (" (pp)" if scale == 100 else ""),
                       "per-seed mean [95% CI]": "; ".join(cis),
                       "CI excludes 0 in every seed": "yes" if significant and same_sign else "no"})
    sections.append(("Paired differences (test, per-seed paired bootstrap)",
                     save_table(frame, pd.DataFrame(pretty), tables, "paired_differences")))

    frame = pd.DataFrame([{"seed": r["seed"], **{k: v for k, v in r["ranking"].items() if not k.startswith("_")}}
                          for r in results])
    pretty = []
    for subset in ("all", "interaction"):
        for name in ("cv", "gru"):
            pretty.append({"scenes": "all with neighbours" if subset == "all" else
                           f"interaction (< {cfg.evaluation.interaction_radius_m} m)",
                           "forecast": "GRU" if name == "gru" else "constant velocity",
                           "mean Spearman ρ ↑": mean_std(frame[f"spearman_{name}_{subset}"], digits=3),
                           "scenes with defined ρ": mean_std(frame[f"spearman_{name}_{subset}_defined"], digits=0)})
    sections.append(("Risk ranking: forecast-based vs recorded-future min clearance of the 8 candidates",
                     save_table(frame, pd.DataFrame(pretty), tables, "ranking_quality")))

    frame = pd.DataFrame([row for r in results for row in r["ablation"]])
    pretty = [{"SafeDiff variant": v, "proxy-risk rate (%)": mean_std(g.proxy_risk, 100),
               "min separation (m)": mean_std(g.min_sep_recorded), "mean |jerk| (m/s³)": mean_std(g.abs_jerk),
               "progress (m)": mean_std(g.progress)} for v, g in frame.groupby("variant", sort=False)]
    sections.append(("Cost-term ablation (test, tuned weights with one term removed)",
                     save_table(frame, pd.DataFrame(pretty), tables, "ablation")))

    frame = pd.DataFrame([row for r in results for row in r["sensitivity"]])
    agg = frame.groupby(["d_safe_m", "method"]).proxy_risk.agg(["mean", "std"]).reset_index()
    agg = agg.rename(columns={"mean": "proxy_risk", "std": "proxy_risk_std"})
    pivot = frame.pivot_table(index="method", columns="d_safe_m", values="proxy_risk", aggfunc=list)
    pretty = pd.DataFrame([{"method": METHOD_LABELS[m], **{f"d_safe = {d} m": mean_std(pivot.loc[m, d], 100)
                                                         for d in pivot.columns}}
                           for m in (*METHODS, "recorded_ego")])
    sections.append(("Proxy-risk rate (%) vs threshold (each method re-tuned on validation per threshold)",
                     save_table(frame, pretty, tables, "d_safe_sensitivity")))
    plot_sensitivity(agg, paths.figures_dir / "d_safe_sensitivity.png", paths.synthetic)

    frame = pd.DataFrame([row for r in results for row in r["per_location"]])
    mean_loc = frame.groupby(["location", "method"])[["proxy_risk", "progress", "scenes"]].mean().reset_index()
    pivot = mean_loc.pivot(index="location", columns="method", values="proxy_risk")[list(METHODS)]
    pretty = pivot.mul(100).round(2).reset_index()
    pretty.columns = ["location"] + [METHOD_LABELS[m] for m in METHODS]
    pretty.insert(1, "test scenes", mean_loc.groupby("location").scenes.first().astype(int).values)
    sections.append(("Proxy-risk rate (%) by location (test, mean over seeds)",
                     save_table(frame, pretty, tables, "per_location")))
    plot_per_location(mean_loc, paths.figures_dir / "per_location_risk.png", paths.synthetic)

    save_json({str(r["seed"]): r["params"] for r in results}, tables / "tuned_parameters.json")
    for r in results:
        pd.DataFrame([{**p, "method": m} for m, grid in r["grids"].items() for p in grid]).to_csv(
            tables / f"tuning_grid_seed{r['seed']}.csv", index=False)
    compute = []
    for kind in ("diffusion", "gru"):
        for seed in seeds:
            summary_path = paths.checkpoints_dir / f"{kind}_seed{seed}" / "summary.json"
            if summary_path.is_file():
                s = load_json(summary_path)
                compute.append({"model": kind, "seed": seed, "parameters": s["parameters"],
                                "train_minutes": s["train_seconds"] / 60, "best_epoch": s["best_epoch"],
                                "epochs": s["epochs"], "peak_train_gpu_mb": s["peak_gpu_memory_mb"]})
    frame = pd.DataFrame(compute)
    pretty = [{"model": kind, "parameters": f"{int(g.parameters.iloc[0]):,}",
               "train time (min)": mean_std(g.train_minutes, digits=1), "best epoch": mean_std(g.best_epoch, digits=0),
               "peak train GPU memory (MB)": mean_std(g.peak_train_gpu_mb, digits=0)}
              for kind, g in frame.groupby("model")] if len(frame) else []
    text = save_table(frame, pd.DataFrame(pretty), tables, "compute")
    lat = pd.DataFrame([{"stage": k, **v} for k, v in latency.items() if isinstance(v, dict)])
    text += "\n\nPer-scene latency (one scene per call, " + str(latency["device"]) + f", {latency['scenes']} scenes):\n\n"
    text += save_table(lat, lat.assign(median_ms=lat.median_ms.round(2), p95_ms=lat.p95_ms.round(2)), tables, "latency")
    if latency.get("peak_inference_memory_mb") is not None:
        text += f"\n\nPeak GPU memory during inference: {latency['peak_inference_memory_mb']:.0f} MB."
    sections.append(("Compute", text))

    logs = {}
    for kind in ("diffusion", "gru"):
        for seed in seeds:
            log_path = paths.checkpoints_dir / f"{kind}_seed{seed}" / "train_log.csv"
            if log_path.is_file():
                logs[f"{kind}_seed{seed}"] = pd.read_csv(log_path)
    plot_training_curves(logs, paths.figures_dir / "training_curves.png", paths.synthetic)
    curves = pd.DataFrame([row for r in results for row in r["curves"]])
    curves = curves.groupby(["forecaster", "swept", "value"])[["proxy_risk", "progress", "abs_jerk"]].mean().reset_index()
    curves.to_csv(tables / "tradeoff_curves_val.csv", index=False)
    plot_tradeoffs(curves, paths.figures_dir / "tradeoff_curves.png", paths.synthetic)
    return "\n\n".join(f"## {title}\n\n{body}" for title, body in sections)


def write_results_md(paths, body: str, n_seeds: int, data: dict) -> None:
    source = "SYNTHETIC scenes - pipeline smoke test, do not report" if paths.synthetic else "INTERACTION"
    header = f"""# SafeDiff results: {source}

Generated by `scripts/3_ddpm/evaluate.py`. Seeds: {n_seeds}. Test scenes: {len(data['test'])}; validation scenes:
{len(data['val'])}. Values are mean ± std over seeds unless stated otherwise.

**How to read these numbers.** *Recorded future* = what the other vehicles actually did in the dataset.
*Forecast* = GRU or constant-velocity prediction. *Proxy risk* = the selected trajectory's box comes within
d_safe of a recorded neighbour. It is **not** a collision rate: other drivers might have reacted differently to
a trajectory the ego never drove, which recorded data cannot show. All methods choose from the same cached
8 candidates per scene; all parameters were tuned on validation only.

![how it works](safediff_how_it_works.gif)
"""
    figures = """
## Figures

- `figures/training_curves.png` - training/validation curves
- `figures/method_comparison.png` - which candidate each method picks (random scenes where picks differ)
- `figures/method_failures.png` - scenes where SafeDiff passes closer to a recorded vehicle than the geometric filter
- `figures/tradeoff_curves.png` - risk vs progress / jerk while sweeping one weight (validation)
- `figures/per_location_risk.png`, `figures/d_safe_sensitivity.png`
- `data_validation/preprocessing_examples.png`, `data_validation/data_checks.json`
"""
    (paths.output_dir / "RESULTS.md").write_text(header + "\n" + body + "\n" + figures, encoding="utf-8")


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Evaluate generation, forecasting and selection; write tables, figures and RESULTS.md.'))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    device = select_device(args.device)
    seeds = args.seeds or list(cfg.evaluation.seeds)
    stats = load_stats(paths.processed_dir)
    data = {split: load_split(paths.processed_dir, split) for split in ("val", "test")}

    results = []
    for seed in seeds:
        results.append(evaluate_seed(seed, cfg, paths, stats, data, device))
        risk = {m: results[-1]["summary"][m]["proxy_risk"] for m in METHODS}
        log(f"seed {seed} proxy-risk: " + ", ".join(f"{m}={100 * v:.2f}%" for m, v in risk.items()))
    latency = measure_latency(cfg, paths, stats, data["test"], results[0]["params"], device)
    log("Latency (median ms): " + ", ".join(f"{k}={v['median_ms']:.1f}" for k, v in latency.items()
                                           if isinstance(v, dict)))
    save_json(latency, paths.tables_dir / "latency.json")

    maps = MapStore(paths.raw_dir)
    for mode, name, title in (("disagree", "method_comparison", "Which candidate each method selects "
                               "(random test scenes where SafeDiff differs from both baselines)"),
                              ("failure", "method_failures", "Cases where SafeDiff's pick passes closer to a "
                               "recorded vehicle than the geometric filter's pick")):
        examples = build_examples(results[0], data["test"], cfg, mode, seed=cfg.seed)
        if examples:
            plot_method_comparison(examples, maps, paths.figures_dir / f"{name}.png", paths.synthetic, title)

    body = aggregate(results, cfg, paths, latency)
    write_results_md(paths, body, len(seeds), data)
    save_json({"seeds": seeds, "environment": environment_summary(), "config": cfg.to_dict()},
              paths.tables_dir / "evaluation_info.json")
    log(f"Wrote {paths.output_dir / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
