from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle, Polygon
from PIL import Image

from src.config import add_common_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.evaluation import Selector, score_pool
from src.inference import load_model
from src.maps import MapStore
from src.sampling import ddim_timesteps, smooth_paths, smoothing_matrix
from src.selection import mean_abs_jerk
from src.utils import log
from src.visualize import Scene, rotate_np, scene_limits

MAIN = ROOT / "results" / "1_ddpm_main_run" / "outputs"
EXT = ROOT / "results" / "3_ddim_extended_study" / "outputs"
K, STEPS, FPS = 16, 10, 12

BG, INK, INK2, GRID = "#111418", "#efefef", "#9c9c9c", "#2a2f36"
C_CAND, C_NBR, C_GRU = "#338ced", "#c9ced6", "#e24d8b"
C_MED, C_CP, C_HUMAN = "#e76624", "#00a888", "#efefef"
C_BAD, C_GOOD = "#dc3c3d", "#0aac23"


@torch.no_grad()
def ddim_trace(model, batch, noise: torch.Tensor, power: float) -> np.ndarray:
    sched, scale = model.scheduler, model.normalizer.pos_std
    cond = model.condition(batch).float().repeat_interleave(noise.shape[0], dim=0)
    x = noise.clone()
    states = [x * scale]
    steps = ddim_timesteps(sched.num_steps, STEPS, power)
    for i, t in enumerate(steps):
        ab = sched.alpha_bar[t]
        ab_prev = sched.alpha_bar[steps[i + 1]] if i + 1 < len(steps) else torch.ones_like(ab)
        eps = model.unet(x, torch.full((x.shape[0],), t, dtype=torch.long), cond).float()
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        if model.clip_sample is not None:
            x0 = x0.clamp(-model.clip_sample, model.clip_sample)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        states.append(x * scale)
    return torch.stack(states).numpy()


@torch.no_grad()
def ddpm_trace(model, batch, noise: torch.Tensor, seed: int) -> np.ndarray:
    sched, scale = model.scheduler, model.normalizer.pos_std
    cond = model.condition(batch).float().repeat_interleave(noise.shape[0], dim=0)
    generator = torch.Generator().manual_seed(seed)
    x, states = noise.clone(), [noise * scale]
    for t in reversed(range(sched.num_steps)):
        eps = model.unet(x, torch.full((x.shape[0],), t, dtype=torch.long), cond)
        x, _ = sched.step(eps, t, x, model.clip_sample, generator)
        states.append(x * scale)
    return torch.stack(states).numpy()


def heading(path: np.ndarray, start_yaw: float = 0.0) -> np.ndarray:
    full = np.vstack([[0.0, 0.0], path])
    d = np.diff(full, axis=0)
    yaw, last = np.zeros(len(path)), start_yaw
    for i, (dx, dy) in enumerate(d):
        if np.hypot(dx, dy) > 0.05:
            last = float(np.arctan2(dy, dx))
        yaw[i] = last
    return yaw


def box(ax, center, yaw, size, color, alpha=0.95, lw=1.2, fill=True, z=5):
    length, width = size
    corners = np.array([[length / 2, width / 2], [-length / 2, width / 2], [-length / 2, -width / 2],
                        [length / 2, -width / 2]])
    pts = rotate_np(corners, np.full(4, yaw)) + center
    ax.add_patch(Polygon(pts, closed=True, facecolor=color if fill else "none", edgecolor=color, alpha=alpha,
                         lw=lw, zorder=z))


class Canvas:
    def __init__(self, panels: int, width_px: int, height_px: int, dpi: int = 100):
        self.fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=BG)
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []
        self.panels = panels

    def axes(self, rects):
        self.fig.clear()
        out = []
        for r in rects:
            ax = self.fig.add_axes(r, facecolor=BG)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            out.append(ax)
        return out

    def grab(self, hold: int = 1) -> None:
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        self.frames.append(img)
        self.durations.append(int(1000 / FPS) * hold)

    def save(self, path: Path) -> None:
        frames = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                  for f in self.frames]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=self.durations, loop=0,
                       optimize=True, disposal=2)
        plt.close(self.fig)
        log(f"wrote {path} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def draw_base(ax, scene: Scene, lines, limits, show_hist=True, nbr_t: int | None = None):
    for line in lines:
        p = rotate_np(line.points - scene.origin[:2], -scene.origin[2])
        ls = (0, (4, 4)) if line.dashed or line.kind == "virtual" else "-"
        width = 1.3 if line.kind in ("curbstone", "road_border") else 0.8
        ax.plot(p[:, 0], p[:, 1], color="#3a414b" if line.kind != "virtual" else "#262b31", lw=width, ls=ls, zorder=1)
    if show_hist:
        ax.plot(scene.ego_hist[:, 0], scene.ego_hist[:, 1], color=C_CAND, lw=2.0, alpha=0.6, zorder=3)
    hist_len = scene.ego_hist.shape[0]
    for i in np.flatnonzero(scene.nbr_valid):
        mask = scene.nbr_hist_mask[i]
        if show_hist and mask.any():
            h = scene.nbr_hist[i][mask, :2]
            ax.plot(h[:, 0], h[:, 1], color=C_NBR, lw=1.2, alpha=0.35, zorder=2)
        if nbr_t is None:
            if mask[-1]:
                box(ax, scene.nbr_hist[i, -1, :2], float(scene.nbr_yaw[i, hist_len - 1]), scene.nbr_size[i], C_NBR,
                    alpha=0.85)
        elif scene.nbr_fut_mask[i, nbr_t]:
            box(ax, scene.nbr_fut[i, nbr_t], float(scene.nbr_yaw[i, hist_len + nbr_t]), scene.nbr_size[i], C_NBR,
                alpha=0.85)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal")


def draw_states(ax, x: np.ndarray, clean: float) -> None:
    for c in x:
        ax.plot(c[:, 0], c[:, 1], color=C_CAND, lw=0.6 + 1.0 * clean, alpha=0.04 + 0.8 * clean ** 2, zorder=4)
        ax.scatter(c[:, 0], c[:, 1], s=7, color=C_CAND, alpha=0.75 - 0.45 * clean, zorder=4, lw=0)


def caption(fig, title: str, sub: str, step: str = "") -> None:
    fig.text(0.03, 0.955, title, color=INK, fontsize=17, weight="bold", va="top", family="DejaVu Sans")
    fig.text(0.03, 0.905, sub, color=INK2, fontsize=11, va="top")
    if step:
        fig.text(0.97, 0.955, step, color=INK2, fontsize=11, va="top", ha="right")


def legend(fig, items, y=0.05):
    x = 0.03
    for label, color, kind in items:
        if kind == "line":
            fig.add_artist(plt.Line2D([x, x + 0.025], [y + 0.006, y + 0.006], color=color, lw=3,
                                      transform=fig.transFigure))
        else:
            fig.add_artist(plt.Rectangle((x + 0.004, y - 0.004), 0.017, 0.02, color=color, transform=fig.transFigure))
        fig.text(x + 0.032, y + 0.006, label, color=INK2, fontsize=10, va="center")
        x += 0.045 + 0.0105 * len(label)


def progress_bar(fig, frac: float, label: str, color=C_CAND, y=0.085):
    fig.add_artist(plt.Rectangle((0.03, y), 0.94, 0.008, color=GRID, transform=fig.transFigure))
    fig.add_artist(plt.Rectangle((0.03, y), 0.94 * max(0.0, min(1.0, frac)), 0.008, color=color,
                                 transform=fig.transFigure))
    fig.text(0.97, y + 0.02, label, color=INK2, fontsize=10, ha="right")


def pipeline_gif(path: Path, s: dict, scene: Scene, lines, limits) -> None:
    cv = Canvas(1, 960, 760)
    rect = [(0.0, 0.11, 1.0, 0.77)]
    foot = f"INTERACTION test scene · {scene.location} · seed-0 model · re-sampled on this PC"
    states, smooth, gru, radius = s["states"], s["smoothed"], s["gru"], s["radius"]
    med, cp = s["pick_medoid"], s["pick_cp"]
    valid = np.flatnonzero(scene.nbr_valid)

    def frame(title, sub, step="", hold=1, draw=None, bar=None, items=()):
        (ax,) = cv.axes(rect)
        if draw:
            draw(ax)
        caption(cv.fig, title, sub, step)
        if bar:
            progress_bar(cv.fig, *bar)
        legend(cv.fig, items)
        cv.fig.text(0.03, 0.014, foot, color="#5f6670", fontsize=8.5, va="bottom")
        cv.grab(hold)

    base = lambda ax, t=None: draw_base(ax, scene, lines, limits, nbr_t=t)
    ego_box = lambda ax: box(ax, (0, 0), 0.0, scene.ego_size, C_CAND, z=7)
    veh = [("ego", C_CAND, "box"), ("neighbours", C_NBR, "box")]

    for _ in range(14):
        frame("The scene: 2 s of history", "The ego car (blue) and its neighbours, as recorded",
              draw=lambda ax: (base(ax), ego_box(ax)), items=veh)

    sub_n = 5
    for i in range(STEPS):
        for j in range(sub_n):
            a = j / sub_n
            x = (1 - a) * states[i] + a * states[i + 1]

            def draw(ax, x=x, clean=(i + a) / STEPS):
                base(ax)
                draw_states(ax, x, clean)
                ego_box(ax)
            frame("Step 1 · Diffusion turns noise into 16 plans", "DDIM sampler: 10 denoising steps instead of 100",
                  f"DDIM step {i + 1}/10", draw=draw, bar=((i + a) / STEPS, f"noise removed {100 * (i + a) / STEPS:.0f}%"),
                  items=[("candidate plans", C_CAND, "line"), *veh[1:]])
    frame("Step 1 · Diffusion turns noise into 16 plans", "DDIM sampler: 10 denoising steps instead of 100",
          "done", hold=10, draw=lambda ax: (base(ax), [ax.plot(c[:, 0], c[:, 1], color=C_CAND, lw=1.3, alpha=0.8,
                                                               zorder=4) for c in states[-1]], ego_box(ax)),
          bar=(1.0, "16 candidate plans"), items=[("candidate plans", C_CAND, "line"), *veh[1:]])

    for j in range(12):
        a = j / 11
        x = (1 - a) * states[-1] + a * smooth

        def draw(ax, x=x):
            base(ax)
            for c in x:
                ax.plot(c[:, 0], c[:, 1], color=C_CAND, lw=1.5, alpha=0.85, zorder=4)
            ego_box(ax)
        frame("Step 2 · Smoothing removes sampling jitter",
              f"Savitzky-Golay filter: jerk {s['jerk_raw']:.0f} → {s['jerk_smooth']:.1f} m/s³ in this scene",
              draw=draw, hold=6 if j == 11 else 1, items=[("candidate plans", C_CAND, "line"), *veh[1:]])

    T = gru.shape[1]
    for j in range(1, 16):
        upto = int(round(j / 15 * T))

        def draw(ax, upto=upto):
            base(ax)
            for c in smooth:
                ax.plot(c[:, 0], c[:, 1], color=C_CAND, lw=1.2, alpha=0.35, zorder=4)
            for m in valid:
                f = gru[m, :upto]
                for t in range(0, upto, 2):
                    ax.add_patch(Circle(f[t], radius[t], color=C_GRU, alpha=0.09, lw=0, zorder=3))
                ax.plot(f[:, 0], f[:, 1], color=C_GRU, lw=2.0, zorder=5)
            ego_box(ax)
        frame("Step 3 · The GRU world model forecasts the neighbours",
              f"Shaded tube = conformal margin: the true path stays inside it {100 * (1 - s['alpha']):.0f}% of the time",
              f"t = {upto / 10:.1f} s", draw=draw, hold=8 if j == 15 else 1,
              items=[("GRU forecast + margin", C_GRU, "line"), ("candidate plans", C_CAND, "line")])

    risk = s["risk"]
    order = np.argsort(risk)

    def draw_scored(ax, show_picks: bool):
        base(ax)
        for m in valid:
            ax.plot(gru[m, :, 0], gru[m, :, 1], color=C_GRU, lw=1.6, alpha=0.7, zorder=5)
            for t in range(0, T, 2):
                ax.add_patch(Circle(gru[m, t], radius[t], color=C_GRU, alpha=0.05, lw=0, zorder=3))
        for k in order[::-1]:
            ax.plot(smooth[k, :, 0], smooth[k, :, 1], color=C_BAD if risk[k] > 1e-6 else C_GOOD, lw=1.4,
                    alpha=0.35 if show_picks else 0.8, zorder=4)
        if show_picks:
            ax.plot(smooth[med, :, 0], smooth[med, :, 1], color=C_MED, lw=4, zorder=8, solid_capstyle="round")
            ax.plot(smooth[cp, :, 0], smooth[cp, :, 1], color=C_CP, lw=4, zorder=9, solid_capstyle="round")
            for k, col, name in ((med, C_MED, "medoid"), (cp, C_CP, "SafeDiff-CP")):
                end = smooth[k, -1]
                ax.text(end[0], end[1] + 1.6, name, color=col, fontsize=12, weight="bold", ha="center", zorder=10)
        ego_box(ax)
    for _ in range(14):
        frame("Step 4 · Score every plan against the forecast", "Red: enters the safety margin · green: stays clear",
              draw=lambda ax: draw_scored(ax, False),
              items=[("risky plan", C_BAD, "line"), ("clear plan", C_GOOD, "line"), ("GRU forecast", C_GRU, "line")])
    for _ in range(20):
        frame("Step 5 · Pick", "Medoid = the 'average' plan, blind to safety · SafeDiff-CP = the safest plan",
              draw=lambda ax: draw_scored(ax, True),
              items=[("medoid pick", C_MED, "line"), ("SafeDiff-CP pick", C_CP, "line"),
                     ("GRU forecast", C_GRU, "line")])

    yaw_med, yaw_cp = heading(smooth[med]), heading(smooth[cp])
    gap_med, gap_cp = s["gap_med"], s["gap_cp"]
    breach = False
    for t in range(T):
        breach = breach or gap_med[t] < 1.0

        def draw(ax, t=t):
            base(ax, t)
            ax.plot(scene.ego_fut[:, 0], scene.ego_fut[:, 1], color=C_HUMAN, lw=1.2, ls=(0, (3, 3)), alpha=0.6, zorder=4)
            for k, col, yaw, gap in ((med, C_MED, yaw_med, gap_med), (cp, C_CP, yaw_cp, gap_cp)):
                ax.plot(smooth[k, :t + 1, 0], smooth[k, :t + 1, 1], color=col, lw=3, zorder=8)
                box(ax, smooth[k, t], yaw[t], scene.ego_size, col, z=9)
                if gap[t] < 1.0:
                    ax.add_patch(Circle(smooth[k, t], 3.6, fill=False, ec=C_BAD, lw=2.5, zorder=10))
        sub = (f"Medoid gap {gap_med[t]:.1f} m · SafeDiff-CP gap {gap_cp[t]:.1f} m"
               + ("  ·  medoid broke the 1 m margin" if breach else ""))
        frame("Step 6 · Drive it: neighbours follow their real recorded paths", sub, f"t = {(t + 1) / 10:.1f} s",
              hold=2, draw=draw, bar=((t + 1) / T, f"{(t + 1) / 10:.1f} / 3.0 s", C_CP),
              items=[("medoid", C_MED, "box"), ("SafeDiff-CP", C_CP, "box"), ("human driver", C_HUMAN, "line")])
    frame("Result in this scene", f"Closest gap — medoid {gap_med.min():.2f} m (unsafe) · SafeDiff-CP "
          f"{gap_cp.min():.2f} m (safe)", hold=36, draw=lambda ax: (base(ax, T - 1), [
              ax.plot(smooth[k, :, 0], smooth[k, :, 1], color=c, lw=3, zorder=8) for k, c in ((med, C_MED), (cp, C_CP))]),
          items=[("medoid", C_MED, "line"), ("SafeDiff-CP", C_CP, "line")])
    cv.save(path)


def compare_gif(path: Path, ddpm: np.ndarray, ddim: np.ndarray, scene: Scene, lines, limits, ms: dict) -> None:
    cv = Canvas(2, 1280, 600)
    rects = [(0.01, 0.12, 0.485, 0.70), (0.505, 0.12, 0.485, 0.70)]
    total = ms["ddpm"]
    n = 60
    for f in range(n + 22):
        clock = min(total, total * f / n)
        ddpm_i = min(100, int(round(100 * clock / total)))
        ddim_i = min(STEPS, int(np.floor(STEPS * clock / ms["ddim"])))
        axes = cv.axes(rects)
        for ax, state, name, done, steps, cost in ((axes[0], ddpm[ddpm_i], "DDPM", ddpm_i, 100, total),
                                                     (axes[1], ddim[ddim_i], "DDIM", ddim_i, STEPS, ms["ddim"])):
            draw_base(ax, scene, lines, limits)
            draw_states(ax, state, done / steps)
            box(ax, (0, 0), 0.0, scene.ego_size, C_CAND, z=7)
            finished = done == steps
            pos = ax.get_position()
            cv.fig.text(pos.x0 + 0.01, 0.835, f"{name} · {steps} steps", color=INK, fontsize=15, weight="bold")
            cv.fig.text(pos.x1 - 0.01, 0.838, f"step {done}/{steps}" + (f"  ✓ done in {cost:.0f} ms" if finished else ""),
                        color=C_GOOD if finished else INK2, fontsize=12, ha="right")
        cv.fig.text(0.03, 0.955, "Same trained model, two ways to sample it", color=INK, fontsize=17, weight="bold",
                    va="top")
        cv.fig.text(0.03, 0.905, "DDIM skips steps: about 10× faster, almost the same plans", color=INK2, fontsize=11,
                    va="top")
        progress_bar(cv.fig, clock / total, f"wall clock on a Tesla T4: {clock:.0f} ms", y=0.075)
        cv.fig.text(0.03, 0.03, f"Measured per scene: DDPM-100 with K = 8 took {ms['ddpm']:.0f} ms; DDIM-10 with K = 16 "
                    f"took {ms['ddim']:.0f} ms (median, 200 test scenes). The plans shown are re-sampled on this PC.",
                    color="#5f6670", fontsize=9)
        cv.grab()
    cv.save(path)


def rnd(a, d=2):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def map_json(scene: Scene, lines, radius=70.0):
    out = []
    for line in lines:
        p = rotate_np(line.points - scene.origin[:2], -scene.origin[2])
        keep = np.linalg.norm(p, axis=1) < radius
        if keep.sum() >= 2:
            out.append({"k": 0 if line.kind in ("curbstone", "road_border") else (2 if line.kind == "virtual" else 1),
                        "p": rnd(p[keep], 1)})
    return out


def scene_json(scene: Scene, lines) -> dict:
    nbrs = []
    for i in np.flatnonzero(scene.nbr_valid):
        hm, fm = scene.nbr_hist_mask[i], scene.nbr_fut_mask[i]
        nbrs.append({"h": rnd(scene.nbr_hist[i][hm, :2]), "f": rnd(scene.nbr_fut[i][fm]), "ft": np.flatnonzero(fm).tolist(),
                     "size": rnd(scene.nbr_size[i]), "yaw": float(np.round(scene.nbr_yaw[i, scene.ego_hist.shape[0] - 1], 3))})
    return {"location": scene.location, "egoHist": rnd(scene.ego_hist[:, :2]), "egoFut": rnd(scene.ego_fut),
            "egoSize": rnd(scene.ego_size), "nbrs": nbrs, "map": map_json(scene, lines)}


def explorer_scenes(test, cfg, maps, count: int) -> list[dict]:
    picks = np.load(MAIN / "cache" / "seed0_test_picks.npz")
    with np.load(MAIN / "cache" / "seed0_test.npz") as cache:
        cands, gru = cache["candidates"], cache["gru_forecast"]
    a = test.arrays
    good = ((picks["min_sep_medoid"] < 1.0) & (picks["min_sep_safediff"] >= 1.0) & a["is_moving"]
            & (a["nbr_valid"].sum(1) >= 3))
    names = test.location_names
    rng = np.random.default_rng(7)
    chosen = []
    for kind in ("Roundabout", "Intersection", "Merging", "Roundabout", "Intersection", "Merging", "Roundabout",
                 "Intersection"):
        pool = [i for i in np.flatnonzero(good & np.array([kind in n for n in names]))
                if names[i] not in {names[j] for j in chosen}] or list(np.flatnonzero(good))
        chosen.append(int(rng.choice(pool)))
    chosen = chosen[:count]
    sub = test.subset(np.array(chosen))
    pool = score_pool(sub, cands[chosen], gru[chosen], cfg, torch.device("cpu"))
    min_rec = pool.clear_rec.amin(-1).numpy()
    min_gru = pool.clear_gru.amin(-1).numpy()
    out = []
    for j, i in enumerate(chosen):
        scene = Scene.from_split(test, i)
        item = scene_json(scene, maps.lines(scene.location))
        item.update({"index": i, "cands": rnd(cands[i]), "gru": rnd(gru[i][scene.nbr_valid]),
                     "minGap": rnd(min_rec[j]), "fcGap": rnd(min_gru[j]),
                     "picks": {m: int(picks[f"pick_{m}"][i]) for m in ("medoid", "geometric_cv", "safediff", "oracle")}})
        item["gapT"] = {m: rnd(pool.clear_rec[j, item["picks"][m]].clamp(max=99).numpy()) for m in ("medoid", "safediff")}
        out.append(item)
    return out


def results_json() -> dict:
    t = EXT / "extended" / "tables"
    read = lambda n: pd.read_csv(t / f"{n}.csv")
    main = read("main_results").groupby("method")[["proxy_risk", "reactive_risk", "overlap", "abs_jerk", "progress",
                                                   "ade"]].agg(["mean", "std"])
    main.columns = [f"{a}_{b}" for a, b in main.columns]
    guide = read("guidance_tradeoff").groupby("step_size")[["test_proxy_risk", "test_min_ade", "test_ade",
                                                           "test_abs_jerk"]].mean().reset_index()
    ks = read("k_sweep").groupby(["method", "K"])["proxy_risk"].agg(["mean", "std"]).reset_index()
    loc = read("per_location").groupby(["location", "method"])[["proxy_risk", "scenes"]].mean().reset_index()
    conf = read("conformal_calibration").groupby("nominal")[["coverage", "radius_1s", "radius_2s",
                                                            "radius_3s"]].mean().reset_index()
    lat = read("latency")
    steps = read("step_sweep").groupby("sampler")[["smoothed_min_ade", "medoid_proxy_risk",
                                                  "safediff_cp_proxy_risk"]].mean().reset_index()
    main_old = pd.read_csv(MAIN / "tables" / "main_results.csv")
    return {"main": main.round(5).reset_index().to_dict("records"), "guidance": guide.round(5).to_dict("records"),
            "kSweep": ks.round(5).to_dict("records"), "perLocation": loc.round(5).to_dict("records"),
            "conformal": conf.round(4).to_dict("records"), "latency": lat.round(2).to_dict("records"),
            "steps": steps.round(5).to_dict("records"),
            "mainRunColumns": list(main_old.columns)[:6]}


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Make the two GIFs and the data file for the interactive 3D page from the saved results.'))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "4_visuals")
    parser.add_argument("--scene", type=int, default=None, help="test-scene index for the GIFs")
    parser.add_argument("--tries", type=int, default=400)
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    for sub in ("1_gifs", "3_interactive"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    torch.set_grad_enabled(False)
    test, stats = load_split(paths.processed_dir, "test"), load_stats(paths.processed_dir)
    maps = MapStore(paths.raw_dir)
    ext = pickle.load(open(EXT / "extended" / "seed0.pkl", "rb"))
    params = ext["params"]["safediff_cp"]
    power = ext["pools_info"]["spacing"]["chosen_power"]
    radii = {a: torch.from_numpy(np.asarray(r)).float() for a, r in ext["conformal"]["radii"].items()}
    matrix = smoothing_matrix(cfg.data.fut_len, ext["smoothing"]["window"], cfg.extended.smoothing_polyorder)
    selector = Selector(stats, cfg.selection.overlap_penalty, radii)
    diffusion = load_model(MAIN / "checkpoints" / "diffusion_seed0" / "best.pt", cpu)
    gru_model = load_model(MAIN / "checkpoints" / "gru_seed0" / "best.pt", cpu)
    per = ext["per_scene"]
    a = test.arrays

    if args.scene is not None:
        order = [args.scene]
    else:
        ok = ((per["medoid"]["proxy_risk"] > 0) & (per["safediff_cp"]["proxy_risk"] == 0) & a["is_moving"]
              & (a["nbr_valid"].sum(1) >= 4) & (np.linalg.norm(a["ego_fut"][:, -1], axis=-1) > 18.0)
              & np.array(["Roundabout" in n or "Intersection" in n for n in test.location_names]))
        order = np.random.default_rng(3).permutation(np.flatnonzero(ok))[:args.tries]
    story = None
    for i in order:
        sub = test.subset(np.array([i]))
        batch = WindowTensors(sub, cpu).batch(slice(0, 1))
        noise = torch.randn((K, cfg.data.fut_len, 2), generator=torch.Generator().manual_seed(int(i)))
        states = ddim_trace(diffusion, batch, noise, power)
        hist = batch["ego_hist"][..., :2]
        raw = torch.from_numpy(states[-1])[None]
        smooth = smooth_paths(raw, hist, matrix)
        gru = gru_model(batch).float()
        pool = score_pool(sub, smooth.numpy(), gru.numpy(), cfg, cpu)
        med = int(selector(pool, "medoid", {})[0])
        cp = int(selector(pool, "safediff_cp", params)[0])
        gaps = pool.clear_rec[0].numpy()
        apart = float(np.linalg.norm(smooth[0, med, -1] - smooth[0, cp, -1]))
        if args.scene is None and not (gaps[med].min() < 0.6 and gaps[cp].min() > 1.8 and apart > 3.0):
            continue
        risk_cp = (pool.clear_gru[0] - radii[params["alpha"]]).amin(-1).numpy()
        fc_gap = pool.clear_gru[0].amin(-1).numpy()
        story = {"index": int(i), "noise": noise, "states": states, "smoothed": smooth[0].numpy(), "gru": gru[0].numpy(),
                 "radius": radii[params["alpha"]].numpy(), "alpha": params["alpha"], "pick_medoid": med,
                 "pick_cp": cp, "gap_med": gaps[med], "gap_cp": gaps[cp],
                 "risk": np.clip(params["risk_margin_m"] - risk_cp, 0, None), "fc_gap": fc_gap,
                 "min_rec": gaps.min(-1),
                 "jerk_raw": float(mean_abs_jerk(raw, hist, cfg.data.dt).mean()),
                 "jerk_smooth": float(mean_abs_jerk(smooth, hist, cfg.data.dt).mean())}
        log(f"GIF scene {i} ({test.location_names[i]}): medoid min gap {gaps[med].min():.2f} m, "
            f"SafeDiff-CP {gaps[cp].min():.2f} m")
        break
    if story is None:
        raise RuntimeError("no suitable scene found; increase --tries or pass --scene")
    scene = Scene.from_split(test, story["index"])
    lines = maps.lines(scene.location)
    limits = scene_limits(scene, extra=[story["smoothed"]], pad=8.0)
    pipeline_gif(args.out / "1_gifs" / "2_ddim_pipeline.gif", story, scene, lines, limits)

    sub = test.subset(np.array([story["index"]]))
    batch = WindowTensors(sub, cpu).batch(slice(0, 1))
    ddpm = ddpm_trace(diffusion, batch, story["noise"], story["index"])
    lat = pd.read_csv(EXT / "extended" / "tables" / "latency.csv").set_index("stage")["median_ms"]
    ms = {"ddpm": float(lat["DDPM-100, K=8 (original)"]), "ddim": float(lat["DDIM-10, K=16"])}
    wide = scene_limits(scene, extra=[ddpm[-1], story["states"][-1]], pad=8.0)
    compare_gif(args.out / "1_gifs" / "1_ddpm_vs_ddim.gif", ddpm, story["states"], scene, lines, wide, ms)

    story_json = scene_json(scene, lines)
    story_json.update({"index": story["index"], "states": rnd(story["states"], 2), "smoothed": rnd(story["smoothed"]),
                       "gru": rnd(story["gru"][scene.nbr_valid]), "radius": rnd(story["radius"]),
                       "picks": {"medoid": story["pick_medoid"], "safediff_cp": story["pick_cp"]},
                       "gapMed": rnd(story["gap_med"]), "gapCp": rnd(story["gap_cp"]),
                       "fcGap": rnd(story["fc_gap"]), "minGap": rnd(story["min_rec"]),
                       "gapT": {"medoid": rnd(np.minimum(story["gap_med"], 99)), "safediff": rnd(np.minimum(story["gap_cp"], 99))},
                       "ddpm": rnd(ddpm[::5], 2)})
    data = {"story": story_json, "scenes": explorer_scenes(test, cfg, maps, 8), "results": results_json(),
            "meta": {"testScenes": int(len(test)), "seeds": 3, "alpha": story["alpha"]}}
    out = args.out / "3_interactive" / "viz_data.json"
    data["meta"]["radius"] = story_json["radius"]
    text = json.dumps(data, separators=(",", ":"))
    out.write_text(text, encoding="utf-8")
    (args.out / "3_interactive" / "viz_data.js").write_text("window.SAFEDIFF_DATA = " + text + ";\n", encoding="utf-8")
    log(f"wrote {out} ({out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
