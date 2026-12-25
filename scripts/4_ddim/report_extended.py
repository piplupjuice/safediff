from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.inference import load_model
from src.reporting import ci_text, markdown_table, mean_std
from src.sampling import RiskGuidance, ddim_sample, smooth_paths, smoothing_matrix
from src.selection import (CostWeights, clearance_over_time, forecast_geometry, forward_progress,
                           mean_squared_jerk, pairwise_gaps, risk_from_clearance, select_by_cost)
from src.utils import cuda_timer, environment_summary, log, save_json, select_device
from src.visualize import apply_style

LABELS = {
    "medoid": "Medoid (vanilla diffusion)",
    "geometric_cv": "Geometric filter (CV forecast)",
    "cost_cv": "Cost J + CV forecast",
    "safediff": "SafeDiff (GRU forecast, uncalibrated)",
    "safediff_cp": "**SafeDiff-CP (GRU + conformal margin)**",
    "guided": "Risk-guided sampling + medoid",
    "guided_cp": "Risk-guided sampling + SafeDiff-CP",
    "oracle": "Reference: oracle (sees recorded future)",
    "recorded_ego": "Reference: recorded human ego",
}
SHORT = {"medoid": "Medoid", "geometric_cv": "Geometric (CV)", "cost_cv": "J + CV", "safediff": "SafeDiff",
         "safediff_cp": "SafeDiff-CP", "guided": "Guided", "guided_cp": "Guided + CP", "oracle": "Oracle",
         "recorded_ego": "Recorded human"}
COLORS = {"medoid": "#7b4fb3", "geometric_cv": "#e07b00", "cost_cv": "#8c564b", "safediff": "#66bd63",
          "safediff_cp": "#1a9850", "guided": "#4393c3", "guided_cp": "#2166ac", "oracle": "#999999",
          "recorded_ego": "#111111"}


def table(frame: pd.DataFrame, directory: Path, name: str, pretty: pd.DataFrame) -> str:
    frame.to_csv(directory / f"{name}.csv", index=False)
    text = markdown_table(pretty)
    (directory / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    return text


@torch.no_grad()
def measure_latency(cfg, paths, stats: dict, r0: dict, device: torch.device) -> pd.DataFrame:
    ext = cfg.extended
    info = r0["pools_info"]
    power, amp = info["spacing"]["chosen_power"], info["amp_check"]["amp"]
    diffusion = load_model(paths.checkpoints_dir / "diffusion_seed0" / "best.pt", device)
    gru = load_model(paths.checkpoints_dir / "gru_seed0" / "best.pt", device)
    test = load_split(paths.processed_dir, "test")
    n = min(cfg.evaluation.latency_scenes, len(test))
    tensors = WindowTensors(test.subset(np.arange(n)), device)
    step, k = cfg.selection.min_heading_step_m, ext.num_candidates
    radii = {a: torch.from_numpy(v).float().to(device) for a, v in r0["conformal"]["radii"].items()}
    penalty = cfg.selection.overlap_penalty
    params = r0["params"]["safediff_cp"]
    weights = CostWeights(params["lambda_R"], params["lambda_S"], params["lambda_P"], params["risk_margin_m"])
    matrix = smoothing_matrix(cfg.data.fut_len, r0["smoothing"]["window"], ext.smoothing_polyorder).to(device)
    eta = r0["guidance"]["chosen_step_size"]
    samplers = {"DDPM-100, K=8 (original)": lambda b: diffusion.sample(b, 8)[0]}
    for s in sorted({*ext.step_sweep, ext.sampler_steps}):
        samplers[f"DDIM-{s}, K={k}"] = (lambda b, s=s: ddim_sample(diffusion, b, k, s, amp=amp, spacing_power=power))

    def guided(b):
        geo = forecast_geometry(gru(b), b, step)
        guide = RiskGuidance(geo.paths, geo.yaw, geo.size, geo.mask, b["ego_size"], ext.guidance_margin_m, eta, step,
                             ext.guidance_smooth_sigma)
        return ddim_sample(diffusion, b, k, ext.sampler_steps, guidance=guide, amp=amp, spacing_power=power)
    samplers[f"Risk-guided DDIM-{ext.sampler_steps}, K={k}"] = guided

    times: dict[str, list[float]] = {name: [] for name in samplers}
    for name in ("GRU forecast", "smoothing", "SafeDiff-CP scoring", f"SafeDiff-CP end-to-end (DDIM-{ext.sampler_steps})"):
        times[name] = []
    main_name = f"DDIM-{ext.sampler_steps}, K={k}"
    for i in range(-5, n):
        batch = tensors.batch(slice(max(i, 0), max(i, 0) + 1))
        record = {}
        for name, fn in samplers.items():
            with cuda_timer(device) as timer:
                out = fn(batch)
            record[name] = timer["seconds"]
            if name == main_name:
                candidates = out
        with cuda_timer(device) as timer:
            forecast = gru(batch)
        record["GRU forecast"] = timer["seconds"]
        with cuda_timer(device) as timer:
            candidates = smooth_paths(candidates, batch["ego_hist"][..., :2], matrix)
        record["smoothing"] = timer["seconds"]
        with cuda_timer(device) as timer:
            geo = forecast_geometry(forecast, batch, step)
            clear = clearance_over_time(pairwise_gaps(candidates, batch["ego_size"], geo, step))
            risk = risk_from_clearance(clear - radii[params["alpha"]], params["risk_margin_m"], penalty)
            select_by_cost(risk, mean_squared_jerk(candidates, batch["ego_hist"][..., :2], cfg.data.dt),
                           forward_progress(candidates), weights, stats["jerk_ref"], stats["progress_ref"])
        record["SafeDiff-CP scoring"] = timer["seconds"]
        record[f"SafeDiff-CP end-to-end (DDIM-{ext.sampler_steps})"] = (record[main_name] + record["GRU forecast"]
                                                                       + record["smoothing"]
                                                                       + record["SafeDiff-CP scoring"])
        if i >= 0:
            for name, value in record.items():
                times[name].append(1000 * value)
    rows = [{"stage": name, "median_ms": float(np.median(v)), "p95_ms": float(np.quantile(v, 0.95))}
            for name, v in times.items()]
    frame = pd.DataFrame(rows)
    frame.attrs["device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    frame.attrs["scenes"] = n
    frame.attrs["amp"] = amp
    return frame


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_k_sweep(frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    agg = frame.groupby(["method", "K"]).proxy_risk.agg(["mean", "std"]).reset_index()
    for method in ("medoid", "geometric_cv", "cost_cv", "safediff", "safediff_cp", "oracle"):
        part = agg[agg.method == method]
        ax.errorbar(part.K, 100 * part["mean"], yerr=100 * part["std"].fillna(0), marker="o", ms=3, capsize=2,
                    label=SHORT[method], color=COLORS[method], ls="--" if method == "oracle" else "-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(frame.K.unique()), [str(k) for k in sorted(frame.K.unique())])
    ax.set_xlabel("candidates per scene K")
    ax.set_ylabel("proxy-risk rate (%), test")
    ax.legend(ncol=2)
    save(fig, path)


def figure_guidance(frame: pd.DataFrame, safediff_cp: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    agg = frame.groupby("step_size")[["test_proxy_risk", "test_min_ade"]].mean().reset_index()
    ax.plot(agg.test_min_ade, 100 * agg.test_proxy_risk, "-o", color=COLORS["guided"], ms=4,
            label="risk-guided sampling + medoid")
    for row in agg.itertuples():
        ax.annotate(f"η={row.step_size:g}", (row.test_min_ade, 100 * row.test_proxy_risk), fontsize=7,
                    xytext=(4, 3), textcoords="offset points")
    ax.scatter(safediff_cp.min_ade.mean(), 100 * safediff_cp.proxy_risk.mean(), marker="*", s=120,
               color=COLORS["safediff_cp"], zorder=5, label="SafeDiff-CP (selection, unguided pool)")
    ax.set_xlabel("minADE$_{16}$ of the pool to the recorded ego (m), test")
    ax.set_ylabel("proxy-risk rate (%), test")
    ax.legend()
    save(fig, path)


def figure_calibration(frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    agg = frame.groupby("nominal").coverage.agg(["mean", "std"]).reset_index()
    ax.plot([0.4, 1.0], [0.4, 1.0], color="#999999", lw=0.8, ls="--", label="ideal")
    ax.errorbar(agg.nominal, agg["mean"], yerr=agg["std"].fillna(0), marker="o", ms=4, capsize=2,
                color=COLORS["safediff_cp"], label="test coverage")
    ax.set_xlabel("nominal coverage 1 − α")
    ax.set_ylabel("empirical coverage (test agents)")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.legend()
    save(fig, path)


def figure_reactive(frame: pd.DataFrame, path: Path) -> None:
    methods = [m for m in LABELS if m in set(frame.method)]
    agg = frame.groupby("method")[["proxy_risk", "reactive_risk"]].mean().reindex(methods)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(methods))
    ax.bar(x - 0.2, 100 * agg.proxy_risk, 0.4, label="recorded neighbours (proxy)", color="#bdbdbd")
    ax.bar(x + 0.2, 100 * agg.reactive_risk, 0.4, label="IDM-reactive neighbours", color=[COLORS[m] for m in methods])
    ax.set_xticks(x, [SHORT[m] for m in methods], rotation=30, ha="right")
    ax.set_ylabel("risk rate (%), test")
    ax.legend()
    save(fig, path)


def figure_steps(steps: pd.DataFrame, latency: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    agg = steps.groupby("sampler")[["smoothed_min_ade", "raw_abs_jerk", "smoothed_abs_jerk"]].mean()
    lat = latency.set_index("stage").median_ms
    for name, row in agg.iterrows():
        match = [s for s in lat.index if s.startswith(name.split(" ")[0] + ",")]
        if not match:
            continue
        ax.scatter(lat[match[0]], row.smoothed_min_ade, s=30, color=COLORS["safediff_cp"] if "DDIM" in name else "#7b4fb3")
        ax.annotate(name, (lat[match[0]], row.smoothed_min_ade), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("sampling latency per scene (ms, log scale)")
    ax.set_ylabel("minADE$_8$ (m), test")
    save(fig, path)


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Combine the extended study over seeds, time the samplers, plot figures and write EXTENDED_RESULTS.md.'))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip_latency", action="store_true")
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    ext = cfg.extended
    seeds = args.seeds or list(cfg.evaluation.seeds)
    device = select_device(args.device)
    results = []
    for seed in seeds:
        with open(paths.output_dir / "extended" / f"seed{seed}.pkl", "rb") as handle:
            results.append(pickle.load(handle))
    out_dir = paths.output_dir / "extended"
    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    apply_style()
    sections = []
    k = ext.num_candidates

    rows = [{"seed": r["seed"], "DDIM spacing power": r["pools_info"]["spacing"]["chosen_power"],
             "fp16 sampling": r["pools_info"]["amp_check"]["amp"], "smoothing window": r["smoothing"]["window"],
             "guidance step size": r["guidance"]["chosen_step_size"],
             "guidance feasible": r["guidance"]["any_feasible"],
             "SafeDiff-CP alpha": r["params"]["safediff_cp"]["alpha"],
             "SafeDiff-CP lambda_R / S / P": "{lambda_R} / {lambda_S} / {lambda_P}".format(**r["params"]["safediff_cp"]),
             "SafeDiff-CP risk margin (m)": r["params"]["safediff_cp"]["risk_margin_m"]} for r in results]
    frame = pd.DataFrame(rows)
    sections.append(("Configuration chosen on validation (per seed)", table(frame, tables, "chosen_configuration",
                                                                             frame.astype(str))))
    save_json({str(r["seed"]): r["params"] for r in results}, tables / "tuned_parameters.json")

    frame = pd.DataFrame([{"seed": r["seed"], "method": m, **s} for r in results for m, s in r["summary"].items()])
    pretty = []
    for m in LABELS:
        part = frame[frame.method == m]
        if part.empty:
            continue
        pretty.append({"method": LABELS[m],
                       "proxy risk (%) ↓": mean_std(part.proxy_risk, 100),
                       "reactive risk (%) ↓": mean_std(part.reactive_risk, 100),
                       "overlap (%) ↓": mean_std(part.overlap, 100),
                       "reactive overlap (%) ↓": mean_std(part.reactive_overlap, 100),
                       "induced hard braking (%) ↓": mean_std(part.hard_brake, 100),
                       "mean |jerk| (m/s³) ↓": mean_std(part.abs_jerk, 1, 1),
                       "progress (m) ↑": mean_std(part.progress),
                       "ADE to human (m)": mean_std(part.ade) if m != "recorded_ego" else "0"})
    sections.append((f"Main comparison (test, K = {k}, DDIM-{ext.sampler_steps}, smoothed, d_safe = "
                     f"{cfg.evaluation.d_safe_eval_m} m)", table(frame, tables, "main_results", pd.DataFrame(pretty))))
    figure_reactive(frame[frame.method.isin(list(LABELS))], figures / "reactive_vs_recorded.png")

    frame = pd.DataFrame([row for r in results for row in r["paired"]])
    pretty = []
    for (base, metric), group in frame.groupby(["baseline", "metric"], sort=False):
        scale = 100 if metric in ("proxy_risk", "reactive_risk") else 1
        significant = all((g.hi < 0) or (g.lo > 0) for g in group.itertuples())
        same_sign = len({np.sign(g.diff) for g in group.itertuples()}) == 1
        pretty.append({"SafeDiff-CP minus": SHORT[base], "metric": metric + (" (pp)" if scale == 100 else ""),
                       "per-seed mean [95% CI]": "; ".join(ci_text(g.diff, g.lo, g.hi, scale) for g in group.itertuples()),
                       "CI excludes 0 in every seed": "yes" if significant and same_sign else "no"})
    sections.append(("Paired differences (test, paired bootstrap per seed)",
                     table(frame, tables, "paired_differences", pd.DataFrame(pretty))))

    rows = []
    for r in results:
        c = r["conformal"]
        for alpha, coverage in c["coverage"].items():
            radius = c["radii"][alpha]
            rows.append({"seed": r["seed"], "alpha": alpha, "nominal": 1 - alpha, "coverage": coverage,
                         "radius_1s": float(radius[9]), "radius_2s": float(radius[19]), "radius_3s": float(radius[-1]),
                         "n_calibration": c["n_calibration"], "n_test_agents": c["n_test_agents"]})
    frame = pd.DataFrame(rows)
    pretty = [{"nominal coverage": f"{1 - a:.2f}", "test coverage": mean_std(g.coverage, digits=3),
               "radius @1 s (m)": mean_std(g.radius_1s), "radius @2 s (m)": mean_std(g.radius_2s),
               "radius @3 s (m)": mean_std(g.radius_3s)} for a, g in frame.groupby("alpha", sort=False)]
    text = table(frame, tables, "conformal_calibration", pd.DataFrame(pretty))
    text += (f"\n\nCalibration agents per seed: {int(frame.n_calibration.iloc[0]):,}; test agents: "
             f"{int(frame.n_test_agents.iloc[0]):,}. Coverage = fraction of test neighbours whose entire recorded "
             "3 s future stays within r_t of the GRU forecast (marginal per agent).")
    sections.append(("Conformal calibration of the GRU forecast", text))
    figure_calibration(frame, figures / "conformal_calibration.png")

    frame = pd.DataFrame([row for r in results for row in r["k_sweep"]])
    pivot = frame.groupby(["method", "K"]).proxy_risk.apply(list).unstack("K")
    pretty = pd.DataFrame([{"method": SHORT[m], **{f"K = {kk}": mean_std(pivot.loc[m, kk], 100) for kk in pivot.columns}}
                           for m in ("medoid", "geometric_cv", "cost_cv", "safediff", "safediff_cp", "oracle")])
    sections.append(("Proxy-risk rate (%) vs number of candidates K (test; each method re-tuned on validation per K)",
                     table(frame, tables, "k_sweep", pretty)))
    figure_k_sweep(frame, figures / "k_sweep.png")

    frame = pd.DataFrame([row for r in results for row in r["guidance"]["curve"]])
    agg = frame.groupby("step_size")
    pretty = pd.DataFrame([{"guidance step size η": f"{eta:g}" + (" (no guidance)" if eta == 0 else ""),
                            "proxy risk (%)": mean_std(g.test_proxy_risk, 100), "pool minADE (m)": mean_std(g.test_min_ade),
                            "ADE of pick to human (m)": mean_std(g.test_ade), "progress (m)": mean_std(g.test_progress),
                            "mean |jerk|": mean_std(g.test_abs_jerk, 1, 1),
                            "passes val constraints": f"{int(g.feasible.sum())}/{len(g)} seeds"} for eta, g in agg])
    chosen = ", ".join(f"seed {r['seed']}: η = {r['guidance']['chosen_step_size']:g}" for r in results)
    text = table(frame, tables, "guidance_tradeoff", pretty)
    text += (f"\n\nChosen on validation ({chosen}): lowest val proxy risk with progress ≥ "
             f"{cfg.selection.progress_floor} × medoid and pool minADE ≤ {ext.guidance_max_minade_ratio} × unguided.")
    sections.append(("Risk-guided sampling: safety vs. staying on the data distribution (test, medoid pick, K = 16)", text))
    cp = pd.DataFrame([{"proxy_risk": r["summary"]["safediff_cp"]["proxy_risk"],
                        "min_ade": next(row["test_min_ade"] for row in r["guidance"]["curve"] if row["step_size"] == 0)}
                       for r in results])
    figure_guidance(frame, cp, figures / "guidance_tradeoff.png")

    frame = pd.DataFrame([row for r in results for row in r["sensitivity"]])
    pivot = frame.groupby(["method", "d_safe_m"]).proxy_risk.apply(list).unstack("d_safe_m")
    pretty = pd.DataFrame([{"method": SHORT[m], **{f"d_safe = {d} m": mean_std(pivot.loc[m, d], 100) for d in pivot.columns}}
                           for m in ("medoid", "geometric_cv", "cost_cv", "safediff", "safediff_cp", "recorded_ego")])
    sections.append(("Proxy-risk rate (%) vs threshold (re-tuned on validation per threshold)",
                     table(frame, tables, "d_safe_sensitivity", pretty)))

    frame = pd.DataFrame([row for r in results for row in r["per_location"]])
    mean_loc = frame.groupby(["location", "method"])[["proxy_risk", "reactive_risk", "scenes"]].mean().reset_index()
    methods = ("medoid", "geometric_cv", "safediff", "safediff_cp", "recorded_ego")
    pivot = mean_loc.pivot(index="location", columns="method", values="proxy_risk")
    pretty = pivot[list(methods)].mul(100).round(2).reset_index()
    pretty.columns = ["location"] + [SHORT[m] for m in methods]
    pretty.insert(1, "test scenes", mean_loc.groupby("location").scenes.first().astype(int).values)
    wins = int((pivot["safediff_cp"] <= pivot[["medoid", "geometric_cv", "cost_cv"]].min(axis=1)).sum())
    text = table(frame, tables, "per_location", pretty)
    text += (f"\n\nSafeDiff-CP's proxy risk is at most that of Medoid, Geometric (CV) and J + CV at {wins}/{len(pivot)} "
             "locations.")
    sections.append(("Proxy-risk rate (%) by location (test, mean over seeds)", text))

    frame = pd.DataFrame([{"seed": r["seed"], "version": v, **r["generation_main"][v]} for r in results
                          for v in ("raw", "smoothed")])
    pretty = pd.DataFrame([{"candidates": v, "minADE (m)": mean_std(g.min_ade, digits=3), "minFDE (m)": mean_std(g.min_fde, digits=3),
                            "mean ADE (m)": mean_std(g.mean_ade, digits=3), "diversity (m)": mean_std(g.diversity, digits=3),
                            "mean |jerk| (m/s³)": mean_std(g.abs_jerk, digits=1)} for v, g in frame.groupby("version", sort=False)])
    sections.append((f"Generator quality (test, DDIM-{ext.sampler_steps}, K = {k}): raw vs. smoothed",
                     table(frame, tables, "generation_quality", pretty)))
    frame = pd.DataFrame([{"seed": r["seed"], **row} for r in results for row in r["smoothing"]["table"]])
    pretty = pd.DataFrame([{"Savitzky-Golay window": "none" if w == 0 else str(w), "val minADE (m)": mean_std(g.val_min_ade, digits=4),
                            "val mean |jerk| (m/s³)": mean_std(g.val_abs_jerk, digits=1)} for w, g in frame.groupby("window")])
    sections.append(("Smoothing window selection (validation)", table(frame, tables, "smoothing_selection", pretty)))
    spacing = pd.DataFrame([{"seed": r["seed"], **row} for r in results for row in r["pools_info"]["spacing"]["table"]])
    pretty = pd.DataFrame([{"spacing power": f"{p:g}" + (" (uniform)" if p == 1 else ""),
                            "val minADE_8 (m)": mean_std(g.val_min_ade_8, digits=4)} for p, g in spacing.groupby("power")])
    sections.append(("DDIM timestep spacing selection (validation subset)",
                     table(spacing, tables, "spacing_selection", pretty)))

    latency = None
    if not args.skip_latency:
        latency = measure_latency(cfg, paths, load_stats(paths.processed_dir), results[0], device)
        text = table(latency, tables, "latency", latency.assign(median_ms=latency.median_ms.round(1),
                                                                 p95_ms=latency.p95_ms.round(1)))
        text += (f"\n\nOne scene per call on {latency.attrs['device']} ({latency.attrs['scenes']} scenes, after 5 warm-up "
                 f"calls; fp16 U-Net: {latency.attrs['amp']}). Seed-0 models. Nothing else ran on the GPU.")
        sections.append(("Per-scene latency", text))
    steps = pd.DataFrame([row for r in results for row in r["step_sweep"]])
    if len(steps):
        cols = [c for c in ("medoid_proxy_risk", "safediff_cp_proxy_risk") if c in steps]
        pretty = pd.DataFrame([{"sampler (K = 8)": name, "minADE (m)": mean_std(g.smoothed_min_ade, digits=3),
                                "minFDE (m)": mean_std(g.smoothed_min_fde, digits=3),
                                "jerk raw → smoothed": f"{g.raw_abs_jerk.mean():.1f} → {g.smoothed_abs_jerk.mean():.1f}",
                                **{f"{c.replace('_proxy_risk', '')} proxy risk (%)": mean_std(g[c], 100) for c in cols}}
                               for name, g in steps.groupby("sampler", sort=False)])
        sections.append(("Sampler steps vs. quality (test, K = 8, smoothed)", table(steps, tables, "step_sweep", pretty)))
        if latency is not None:
            figure_steps(steps, latency, figures / "steps_vs_latency.png")

    header = f"""# SafeDiff extended study: INTERACTION

Generated by `scripts/4_ddim/report_extended.py`. Seeds: {len(results)} ({', '.join(str(r['seed']) for r in results)}).
Test scenes: {results[0]['scenes']['test']:,}; validation scenes: {results[0]['scenes']['val']:,}. Values are mean ± std over
seeds unless stated. The diffusion and GRU checkpoints are the trained models of the main run (no retraining).

*Proxy risk*: the chosen plan's box comes within d_safe of a **recorded** neighbour. *Reactive risk*: the same test after
re-simulating the neighbours with IDM car-following along their recorded paths (they brake for the ego if it is on
their path ahead). Neither is a collision rate. Every choice (sampler spacing, smoothing, weights, conformal level,
guidance step size) was made on validation only; test was used once.
"""
    figure_list = """
## Figures (extended/figures/)

- `reactive_vs_recorded.png` - risk against recorded vs. IDM-reactive neighbours, per method
- `k_sweep.png` - proxy risk vs. number of candidates
- `guidance_tradeoff.png` - risk-guided sampling: risk vs. distance from the data distribution
- `conformal_calibration.png` - nominal vs. empirical coverage of the conformal forecast radii
- `steps_vs_latency.png` - sampler latency vs. accuracy
"""
    body = "\n\n".join(f"## {title}\n\n{text}" for title, text in sections)
    (paths.output_dir / "EXTENDED_RESULTS.md").write_text(header + "\n" + body + "\n" + figure_list, encoding="utf-8")
    save_json({"seeds": seeds, "environment": environment_summary(), "config": cfg.to_dict()},
              tables / "evaluation_info.json")
    log(f"Wrote {paths.output_dir / 'EXTENDED_RESULTS.md'}")


if __name__ == "__main__":
    main()
