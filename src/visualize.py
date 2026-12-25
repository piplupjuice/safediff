from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

from .geometry import rotate_np
from .maps import LINE_STYLES, MapLine

COLORS = {
    "ego": "#1f4e9c", "ego_box": "#3b75d6", "recorded": "#111111", "neighbour": "#6b6b6b",
    "candidate": "#9cc3e6", "gru": "#d6336c", "cv": "#c9a227",
    "medoid": "#7b4fb3", "geometric_cv": "#e07b00", "cost_cv": "#8c564b", "safediff": "#1a9850",
}
METHOD_SHORT = {"medoid": "Medoid", "geometric_cv": "Geometric (CV)", "cost_cv": "J + CV", "safediff": "SafeDiff"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
        "font.family": "DejaVu Sans",
    })


def watermark(fig: plt.Figure, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC DATA\nnot INTERACTION results", ha="center", va="center", fontsize=30,
                 color="red", alpha=0.18, rotation=20, transform=fig.transFigure, zorder=100)


@dataclass
class Scene:
    ego_hist: np.ndarray
    ego_fut: np.ndarray
    ego_size: np.ndarray
    nbr_hist: np.ndarray
    nbr_hist_mask: np.ndarray
    nbr_fut: np.ndarray
    nbr_fut_mask: np.ndarray
    nbr_yaw: np.ndarray
    nbr_size: np.ndarray
    nbr_valid: np.ndarray
    origin: np.ndarray
    location: str

    @classmethod
    def from_split(cls, data, index: int) -> "Scene":
        a = data.arrays
        return cls(*(a[k][index] for k in ("ego_hist", "ego_fut", "ego_size", "nbr_hist", "nbr_hist_mask", "nbr_fut",
                                           "nbr_fut_mask", "nbr_yaw", "nbr_size", "nbr_valid", "origin")),
                   location=data.locations[int(a["location_idx"][index])])


def draw_map(ax: plt.Axes, lines: Sequence[MapLine], origin: np.ndarray) -> None:
    for line in lines:
        local = rotate_np(line.points - origin[:2], -origin[2])
        style = dict(LINE_STYLES[line.kind])
        if line.dashed:
            style["ls"] = "--"
        ax.plot(local[:, 0], local[:, 1], color=style["color"], lw=style["lw"], ls=style["ls"], zorder=1)


def draw_box(ax: plt.Axes, center: np.ndarray, yaw: float, size: np.ndarray, color: str, alpha: float = 0.9,
             zorder: int = 4, fill: bool = True) -> None:
    length, width = size
    corners = np.array([[length / 2, width / 2], [-length / 2, width / 2], [-length / 2, -width / 2],
                        [length / 2, -width / 2]])
    world = rotate_np(corners, np.full(4, yaw)) + center
    ax.add_patch(Polygon(world, closed=True, facecolor=color if fill else "none", edgecolor=color, alpha=alpha,
                         lw=1.0, zorder=zorder))


def scene_limits(scene: Scene, extra: Sequence[np.ndarray] = (), pad: float = 6.0) -> tuple:
    points = [scene.ego_hist[:, :2], scene.ego_fut]
    for i in np.flatnonzero(scene.nbr_valid):
        points.append(scene.nbr_hist[i][scene.nbr_hist_mask[i], :2])
        points.append(scene.nbr_fut[i][scene.nbr_fut_mask[i]])
    points.extend(np.asarray(e).reshape(-1, 2) for e in extra)
    allp = np.concatenate([p for p in points if len(p)])
    allp = allp[np.linalg.norm(allp, axis=1) < 60]
    low, high = allp.min(0) - pad, allp.max(0) + pad
    center, half = (low + high) / 2, max((high - low).max() / 2, 20.0)
    return (center[0] - half, center[0] + half), (center[1] - half * 0.75, center[1] + half * 0.75)


def draw_scene_base(ax: plt.Axes, scene: Scene, map_lines: Sequence[MapLine], show_recorded: bool,
                    history_upto: int | None = None) -> None:
    draw_map(ax, map_lines, scene.origin)
    h = scene.ego_hist.shape[0] if history_upto is None else history_upto
    ego = scene.ego_hist[:h, :2]
    ax.plot(ego[:, 0], ego[:, 1], color=COLORS["ego"], lw=2.2, zorder=6, solid_capstyle="round")
    ego_yaw = 0.0 if h == scene.ego_hist.shape[0] else float(np.arctan2(*scene.ego_hist[h - 1, 3:1:-1]))
    draw_box(ax, ego[-1], ego_yaw, scene.ego_size, COLORS["ego_box"], zorder=7)
    for i in np.flatnonzero(scene.nbr_valid):
        mask = scene.nbr_hist_mask[i, :h]
        if not mask.any():
            continue
        hist = scene.nbr_hist[i, :h][mask, :2]
        ax.plot(hist[:, 0], hist[:, 1], color=COLORS["neighbour"], lw=1.4, zorder=3)
        last = np.flatnonzero(mask)[-1]
        draw_box(ax, hist[-1], float(scene.nbr_yaw[i, last]), scene.nbr_size[i], COLORS["neighbour"], alpha=0.75)
        if show_recorded:
            fut = scene.nbr_fut[i][scene.nbr_fut_mask[i]]
            ax.plot(fut[:, 0], fut[:, 1], color=COLORS["neighbour"], lw=1.0, ls=":", zorder=3)
    if show_recorded:
        ax.plot(scene.ego_fut[:, 0], scene.ego_fut[:, 1], color=COLORS["recorded"], lw=1.4, ls="--", zorder=6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_data_examples(scenes: list[Scene], maps, path: Path, synthetic: bool) -> None:
    apply_style()
    cols = 5
    rows = int(np.ceil(len(scenes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows + 0.6))
    for ax, scene in zip(np.atleast_1d(axes).ravel(), scenes):
        draw_scene_base(ax, scene, maps.lines(scene.location), show_recorded=True)
        ax.set_xlim(*scene_limits(scene)[0])
        ax.set_ylim(*scene_limits(scene)[1])
        ax.set_title(scene.location.replace("_", " "), fontsize=8)
    for ax in np.atleast_1d(axes).ravel()[len(scenes):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COLORS["ego"], lw=2, label="ego history (2 s)"),
               plt.Line2D([], [], color=COLORS["recorded"], ls="--", label="ego recorded future (3 s)"),
               plt.Line2D([], [], color=COLORS["neighbour"], lw=1.4, label="neighbour history"),
               plt.Line2D([], [], color=COLORS["neighbour"], ls=":", label="neighbour recorded future")]
    fig.legend(handles=handles, loc="lower center", ncol=4)
    source = "synthetic" if synthetic else "INTERACTION"
    fig.suptitle(f"Preprocessed {source} windows (ego frame, up to 8 neighbours within 50 m)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def plot_method_comparison(examples: list[dict], maps, path: Path, synthetic: bool, title: str) -> None:
    apply_style()
    methods = list(METHOD_SHORT)
    fig, axes = plt.subplots(len(examples), len(methods), figsize=(3.4 * len(methods), 3.6 * len(examples) + 0.8),
                             squeeze=False)
    for r, example in enumerate(examples):
        scene: Scene = example["scene"]
        xlim, ylim = scene_limits(scene, [example["candidates"]])
        for c, method in enumerate(methods):
            ax = axes[r, c]
            draw_scene_base(ax, scene, maps.lines(scene.location), show_recorded=True)
            for cand in example["candidates"]:
                ax.plot(cand[:, 0], cand[:, 1], color=COLORS["candidate"], lw=1.0, zorder=4)
            forecast = example["cv"] if method in ("geometric_cv", "cost_cv") else example["gru"]
            if method != "medoid":
                for i in np.flatnonzero(scene.nbr_valid):
                    color = COLORS["cv"] if method in ("geometric_cv", "cost_cv") else COLORS["gru"]
                    ax.plot(forecast[i, :, 0], forecast[i, :, 1], color=color, lw=1.0, zorder=3, alpha=0.9)
            chosen = example["candidates"][example["picks"][method]]
            ax.plot(chosen[:, 0], chosen[:, 1], color=COLORS[method], lw=2.6, zorder=8)
            sep = example["min_sep"][method]
            ax.set_title(f"{METHOD_SHORT[method]}\nrecorded-future min gap {sep:.1f} m", fontsize=8)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
        axes[r, 0].set_ylabel(scene.location.replace("_", " "), fontsize=8)
    handles = [plt.Line2D([], [], color=COLORS["candidate"], label="8 diffusion candidates"),
               plt.Line2D([], [], color=COLORS["gru"], label="GRU forecast"),
               plt.Line2D([], [], color=COLORS["cv"], label="constant-velocity forecast"),
               plt.Line2D([], [], color=COLORS["recorded"], ls="--", label="ego recorded future"),
               plt.Line2D([], [], color=COLORS["neighbour"], ls=":", label="neighbour recorded future")]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(logs: dict[str, pd.DataFrame], path: Path, synthetic: bool) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for name, frame in logs.items():
        kind = "diffusion" if name.startswith("diffusion") else "gru"
        if kind == "diffusion":
            axes[0].plot(frame["epoch"], frame["train_loss"], label=name, lw=1)
            if "val_min_ade" in frame:
                valid = frame.dropna(subset=["val_min_ade"])
                axes[1].plot(valid["epoch"], valid["val_min_ade"], marker="o", ms=3, label=name)
        else:
            valid = frame.dropna(subset=["val_ade"]) if "val_ade" in frame else frame
            axes[2].plot(valid["epoch"], valid["val_ade"], label=f"{name} (GRU)")
            if "val_cv_ade" in valid:
                axes[2].axhline(valid["val_cv_ade"].iloc[0], color="grey", ls="--", lw=1)
    axes[0].set(title="Diffusion training loss (epsilon MSE)", xlabel="epoch", yscale="log")
    axes[1].set(title="Diffusion validation minADE$_8$ (m)", xlabel="epoch")
    axes[2].set(title="GRU validation neighbour ADE (m); dashed = CV", xlabel="epoch")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def plot_tradeoffs(curves: pd.DataFrame, path: Path, synthetic: bool) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (forecaster, weight), group in curves.groupby(["forecaster", "swept"]):
        group = group.sort_values("value")
        color = COLORS["safediff"] if forecaster == "gru" else COLORS["cost_cv"]
        marker = {"lambda_R": "o", "lambda_S": "s", "lambda_P": "^"}[weight]
        label = f"{'GRU' if forecaster == 'gru' else 'CV'}: sweep {weight}"
        axes[0].plot(group["progress"], 100 * group["proxy_risk"], marker=marker, color=color, ms=4, lw=1,
                     label=label, alpha=0.9)
        axes[1].plot(group["abs_jerk"], 100 * group["proxy_risk"], marker=marker, color=color, ms=4, lw=1,
                     label=label, alpha=0.9)
    axes[0].set(xlabel="mean forward progress (m)", ylabel="proxy-risk rate (%)",
                title="Risk vs progress (validation)")
    axes[1].set(xlabel="mean |jerk| (m/s$^3$)", ylabel="proxy-risk rate (%)", title="Risk vs jerk (validation)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def location_label(location: str) -> str:
    parts = location.split("_")
    if len(parts) < 4:
        return location
    return f"{parts[2]}\n{' '.join(parts[3:])} ({parts[1]})"


def plot_per_location(frame: pd.DataFrame, path: Path, synthetic: bool) -> None:
    apply_style()
    pivot = frame.pivot(index="location", columns="method", values="proxy_risk").reindex(columns=list(METHOD_SHORT))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    width = 0.8 / len(pivot.columns)
    x = np.arange(len(pivot))
    for i, method in enumerate(pivot.columns):
        ax.bar(x + i * width, 100 * pivot[method], width, color=COLORS[method], label=METHOD_SHORT[method])
    ax.set_xticks(x + 0.4 - width / 2, [location_label(loc) for loc in pivot.index], fontsize=8)
    ax.set(ylabel="proxy-risk rate (%)", title="Proxy-risk rate by location (test)")
    ax.legend(ncol=4)
    fig.tight_layout()
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def plot_sensitivity(frame: pd.DataFrame, path: Path, synthetic: bool) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for method, group in frame.groupby("method"):
        if method not in METHOD_SHORT:
            continue
        group = group.sort_values("d_safe_m")
        ax.errorbar(group["d_safe_m"], 100 * group["proxy_risk"], yerr=100 * group["proxy_risk_std"].fillna(0),
                    marker="o", capsize=3, color=COLORS[method], label=METHOD_SHORT[method])
    ax.set(xlabel="d_safe (m)", ylabel="proxy-risk rate (%)", title="Sensitivity to the risk threshold (test)")
    ax.legend()
    fig.tight_layout()
    watermark(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


STAGES = ["1  Observe 2 s of traffic history",
          "2  Diffusion: sample 8 ego candidates",
          "3  GRU world model: forecast neighbours",
          "4  Score J = λR·R + λS·S − λP·P, pick lowest",
          "5  Check against the recorded future"]


def render_pipeline_gif(demo: dict, map_lines: Sequence[MapLine], path: Path, synthetic: bool) -> int:
    import imageio.v3 as iio

    apply_style()
    scene: Scene = demo["scene"]
    xlim, ylim = scene_limits(scene, [demo["candidates"]] + list(demo["intermediates"].values())[-1:])
    frames, durations = [], []
    fig = plt.figure(figsize=(12, 6.2), dpi=80)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[0.8, 1.6], wspace=0.08, hspace=0.25)
    ax_scene = fig.add_subplot(grid[:, 0])
    ax_steps = fig.add_subplot(grid[0, 1])
    ax_bars = fig.add_subplot(grid[1, 1])
    k = len(demo["candidates"])

    def grab(duration_ms: int) -> None:
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        durations.append(duration_ms)

    def frame(stage: int, history_upto: int | None = None, cand: np.ndarray | None = None, cand_label: str = "",
              forecast_upto: int = 0, show_scores: bool = False, reveal: bool = False) -> None:
        for ax in (ax_scene, ax_steps, ax_bars):
            ax.clear()
        draw_scene_base(ax_scene, scene, map_lines, show_recorded=reveal, history_upto=history_upto)
        if cand is not None:
            for j, c in enumerate(cand):
                picked = show_scores and j == demo["picks"]["safediff"]
                ax_scene.plot(c[:, 0], c[:, 1], color=COLORS["safediff"] if picked else COLORS["candidate"],
                              lw=3.0 if picked else 1.2, zorder=9 if picked else 5)
                if show_scores:
                    ax_scene.text(c[-1, 0], c[-1, 1], str(j + 1), fontsize=7, color="#333", zorder=10)
        if show_scores:
            for method in ("medoid", "geometric_cv"):
                c = demo["candidates"][demo["picks"][method]]
                ax_scene.plot(c[:, 0], c[:, 1], color=COLORS[method], lw=1.8, ls=(0, (4, 2)), zorder=8)
        if forecast_upto:
            for i in np.flatnonzero(scene.nbr_valid):
                ax_scene.plot(demo["cv"][i, :forecast_upto, 0], demo["cv"][i, :forecast_upto, 1], color=COLORS["cv"],
                              lw=1.0, ls="--", zorder=4, alpha=0.8)
                ax_scene.plot(demo["gru"][i, :forecast_upto, 0], demo["gru"][i, :forecast_upto, 1],
                              color=COLORS["gru"], lw=1.8, zorder=5)
        ax_scene.set_xlim(*xlim)
        ax_scene.set_ylim(*ylim)
        ax_scene.set_title(cand_label or demo["caption"], fontsize=10)
        handles = [plt.Line2D([], [], color=COLORS["ego"], lw=2, label="ego history"),
                   plt.Line2D([], [], color=COLORS["candidate"], label="diffusion candidates"),
                   plt.Line2D([], [], color=COLORS["gru"], lw=1.8, label="GRU forecast"),
                   plt.Line2D([], [], color=COLORS["cv"], ls="--", label="constant velocity"),
                   plt.Line2D([], [], color=COLORS["safediff"], lw=3, label="SafeDiff pick"),
                   plt.Line2D([], [], color=COLORS["medoid"], ls="--", label="medoid pick"),
                   plt.Line2D([], [], color=COLORS["geometric_cv"], ls="--", label="geometric pick")]
        if reveal:
            handles.append(plt.Line2D([], [], color=COLORS["recorded"], ls="--", label="recorded future (eval only)"))
        ax_scene.legend(handles=handles, loc="lower left", fontsize=7, ncol=2, frameon=True, framealpha=0.85)

        ax_steps.axis("off")
        for i, text in enumerate(STAGES):
            ax_steps.text(0.0, 0.9 - i * 0.2, text, fontsize=10, transform=ax_steps.transAxes,
                          weight="bold" if i == stage else "normal", color="#111" if i == stage else "#999")
        ax_steps.set_title("SafeDiff pipeline", loc="left", fontsize=11, weight="bold")

        if show_scores:
            terms = demo["terms"]
            x = np.arange(1, k + 1)
            w = 0.2
            ax_bars.bar(x - 1.5 * w, terms["R_w"], w, color="#d6336c", label="λR·R (risk)")
            ax_bars.bar(x - 0.5 * w, terms["S_w"], w, color="#6c757d", label="λS·S/S_ref (jerk)")
            ax_bars.bar(x + 0.5 * w, -terms["P_w"], w, color="#4dabf7", label="−λP·P/P_ref (progress)")
            ax_bars.bar(x + 1.5 * w, terms["J"], w, color="#222", label="J (total)")
            best = demo["picks"]["safediff"]
            ax_bars.axvspan(best + 1 - 0.45, best + 1 + 0.45, color=COLORS["safediff"], alpha=0.15)
            ax_bars.axhline(0, color="#444", lw=0.6)
            ax_bars.set_xticks(x)
            ax_bars.set(xlabel="candidate", title="Cost terms per candidate (lowest J is selected)")
            ax_bars.legend(fontsize=7, ncol=2)
            if reveal:
                lines = [f"{METHOD_SHORT[m]}: recorded-future min gap {demo['min_sep'][m]:.1f} m"
                         for m in ("medoid", "geometric_cv", "safediff")]
                ax_bars.text(0.02, -0.32, "\n".join(lines), transform=ax_bars.transAxes, fontsize=8, va="top")
        else:
            ax_bars.axis("off")
        watermark(fig, synthetic)

    hist_len = scene.ego_hist.shape[0]
    for upto in range(2, hist_len + 1, 3):
        frame(0, history_upto=upto, cand_label=f"Observed history  t = {(upto - hist_len) * 0.1:+.1f} s")
        grab(200)
    grab(700)
    for step in sorted(demo["intermediates"], reverse=True):
        frame(1, cand=demo["intermediates"][step], cand_label=f"Reverse diffusion: denoising step {step}")
        grab(450 if step == 0 else 220)
    for upto in range(3, scene.nbr_fut.shape[1] + 1, 3):
        frame(2, cand=demo["candidates"], forecast_upto=upto,
              cand_label=f"GRU forecast of the neighbours  +{upto * 0.1:.1f} s (dashed = constant velocity)")
        grab(200)
    grab(700)
    frame(3, cand=demo["candidates"], forecast_upto=scene.nbr_fut.shape[1], show_scores=True,
          cand_label="Every candidate is scored against the same forecast")
    grab(2600)
    frame(4, cand=demo["candidates"], forecast_upto=scene.nbr_fut.shape[1], show_scores=True, reveal=True,
          cand_label="Recorded future revealed (used only for offline evaluation)")
    grab(3800)
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), extension=".gif", duration=durations, loop=0)
    return len(frames)
