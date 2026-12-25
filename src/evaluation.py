from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import Config
from .dataset import SplitData, WindowTensors
from .metrics import bootstrap_mean_ci, diversity, min_of_k_errors, spearman_per_scene, trajectory_ade_fde
from .models.constant_velocity import ego_cv_forecast, neighbour_cv_forecast
from .selection import (CostWeights, clearance_over_time, forecast_geometry, forward_progress, mean_abs_jerk,
                        mean_squared_jerk, pairwise_gaps, recorded_geometry, risk_from_clearance, select_by_cost,
                        select_geometric, select_medoid, time_to_collision)

SCENARIO_KINDS = ("Roundabout", "Merging", "Intersection")
METHODS = ("medoid", "geometric_cv", "cost_cv", "safediff")
METHOD_LABELS = {
    "medoid": "Medoid (vanilla diffusion)",
    "geometric_cv": "Geometric filter (CV forecast)",
    "cost_cv": "Cost J + CV forecast (ablation)",
    "safediff": "SafeDiff: cost J + GRU forecast",
    "recorded_ego": "Reference: recorded ego future",
    "oracle": "Reference: oracle (uses recorded future)",
}


@dataclass
class ScoredPool:
    candidates: torch.Tensor
    clear_rec: torch.Tensor
    clear_cv: torch.Tensor
    clear_gru: torch.Tensor
    ttc_cv: torch.Tensor
    sq_jerk: torch.Tensor
    abs_jerk: torch.Tensor
    progress: torch.Tensor
    ade: torch.Tensor
    fde: torch.Tensor
    reference: dict = field(default_factory=dict)
    location: np.ndarray = None
    is_moving: np.ndarray = None


@torch.no_grad()
def score_pool(data: SplitData, candidates: np.ndarray, gru_forecast: np.ndarray, cfg: Config,
               device: torch.device, chunk: int = 128) -> ScoredPool:
    tensors = WindowTensors(data, device)
    dt, horizon = cfg.data.dt, cfg.data.fut_len
    step = cfg.selection.min_heading_step_m
    parts: dict[str, list[torch.Tensor]] = {}

    def add(name: str, value: torch.Tensor) -> None:
        parts.setdefault(name, []).append(value.float().cpu())

    for start in range(0, len(tensors), chunk):
        index = slice(start, min(start + chunk, len(tensors)))
        batch = tensors.batch(index)
        cands = torch.from_numpy(candidates[index]).to(device)
        gru = torch.from_numpy(gru_forecast[index]).to(device)
        size = batch["ego_size"]
        recorded = recorded_geometry(batch)
        cv = forecast_geometry(neighbour_cv_forecast(batch, horizon, dt), batch, step)
        learned = forecast_geometry(gru, batch, step)

        add("clear_rec", clearance_over_time(pairwise_gaps(cands, size, recorded, step)))
        gaps_cv = pairwise_gaps(cands, size, cv, step)
        add("clear_cv", clearance_over_time(gaps_cv))
        add("ttc_cv", time_to_collision(gaps_cv, cands, cv, dt))
        add("clear_gru", clearance_over_time(pairwise_gaps(cands, size, learned, step)))
        history = batch["ego_hist"][..., :2]
        add("sq_jerk", mean_squared_jerk(cands, history, dt))
        add("abs_jerk", mean_abs_jerk(cands, history, dt))
        add("progress", forward_progress(cands))
        error = torch.linalg.norm(cands - batch["ego_fut"][:, None], dim=-1)
        add("ade", error.mean(-1))
        add("fde", error[..., -1])

        own = batch["ego_fut"][:, None]
        add("ref_clear_rec", clearance_over_time(pairwise_gaps(own, size, recorded, step))[:, 0])
        add("ref_abs_jerk", mean_abs_jerk(own, history, dt)[:, 0])
        add("ref_progress", forward_progress(own)[:, 0])

    merged = {name: torch.cat(values) for name, values in parts.items()}
    reference = {key[4:]: merged.pop(key) for key in list(merged) if key.startswith("ref_")}
    return ScoredPool(candidates=torch.from_numpy(candidates), reference=reference,
                      location=data.location_names, is_moving=data.arrays["is_moving"], **merged)


COST_CLEARANCE = {"cost_cv": "clear_cv", "safediff": "clear_gru", "oracle": "clear_rec"}


def cost_risk(pool: ScoredPool, method: str, margin: float, overlap_penalty: float,
              memo: dict | None = None) -> torch.Tensor:
    key = (method, margin)
    if memo is not None and key in memo:
        return memo[key]
    risk = risk_from_clearance(getattr(pool, COST_CLEARANCE[method]), margin, overlap_penalty)
    if memo is not None:
        memo[key] = risk
    return risk


def select(pool: ScoredPool, method: str, params: dict, stats: dict, overlap_penalty: float,
           memo: dict | None = None) -> torch.Tensor:
    if method == "medoid":
        return select_medoid(pool.candidates)
    if method == "geometric_cv":
        return select_geometric(pool.clear_cv.amin(-1), pool.ttc_cv, pool.progress, params["d_min_m"],
                                params["ttc_s"])
    weights = CostWeights(params["lambda_R"], params["lambda_S"], params["lambda_P"], params["risk_margin_m"])
    risk = cost_risk(pool, method, weights.risk_margin_m, overlap_penalty, memo)
    return select_by_cost(risk, pool.sq_jerk, pool.progress, weights, stats["jerk_ref"], stats["progress_ref"])


def medoid_index(candidates: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    out = []
    for start in range(0, candidates.shape[0], chunk):
        c = candidates[start:start + chunk]
        pairwise = torch.linalg.norm(c[:, :, None] - c[:, None], dim=-1).mean(-1)
        out.append(pairwise.sum(-1).argmin(-1))
    return torch.cat(out)


class Selector:
    def __init__(self, stats: dict, penalty: float, radii: dict[float, torch.Tensor]):
        self.stats, self.penalty, self.radii = stats, penalty, radii

    def __call__(self, pool: ScoredPool, method: str, params: dict, memo: dict | None = None) -> torch.Tensor:
        memo = {} if memo is None else memo
        if method == "medoid":
            if "medoid" not in memo:
                memo["medoid"] = medoid_index(pool.candidates)
            return memo["medoid"]
        if method == "safediff_cp":
            key = ("cp", params["alpha"], params["risk_margin_m"])
            if key not in memo:
                clearance = pool.clear_gru - self.radii[params["alpha"]]
                memo[key] = risk_from_clearance(clearance, params["risk_margin_m"], self.penalty)
            weights = CostWeights(params["lambda_R"], params["lambda_S"], params["lambda_P"], params["risk_margin_m"])
            return select_by_cost(memo[key], pool.sq_jerk, pool.progress, weights, self.stats["jerk_ref"],
                                  self.stats["progress_ref"])
        return select(pool, method, params, self.stats, self.penalty, memo)


def outcomes(pool: ScoredPool, index: torch.Tensor | None, d_eval: float) -> dict[str, np.ndarray]:
    if index is None:
        clear_rec, abs_jerk, progress = pool.reference["clear_rec"], pool.reference["abs_jerk"], pool.reference["progress"]
        ade = fde = torch.zeros(len(progress))
        clear_cv = clear_gru = None
    else:
        rows = torch.arange(len(index))
        clear_rec, clear_cv, clear_gru = pool.clear_rec[rows, index], pool.clear_cv[rows, index], pool.clear_gru[rows, index]
        abs_jerk, progress = pool.abs_jerk[rows, index], pool.progress[rows, index]
        ade, fde = pool.ade[rows, index], pool.fde[rows, index]

    def separation(clearance: torch.Tensor | None) -> np.ndarray:
        if clearance is None:
            return np.full(len(progress), np.nan)
        value = clearance.amin(-1).numpy()
        return np.where(np.isfinite(value), value, np.nan)

    min_rec = clear_rec.amin(-1).numpy()
    return {
        "proxy_risk": (min_rec < d_eval).astype(float),
        "overlap": (min_rec <= 0).astype(float),
        "min_sep_recorded": separation(clear_rec),
        "min_sep_cv": separation(clear_cv),
        "min_sep_gru": separation(clear_gru),
        "abs_jerk": abs_jerk.numpy(),
        "progress": progress.numpy(),
        "ade": ade.numpy(),
        "fde": fde.numpy(),
    }


def summarise(per_scene: dict[str, np.ndarray], samples: int, seed: int) -> dict[str, float]:
    row = {}
    for key in ("proxy_risk", "overlap", "min_sep_recorded", "min_sep_cv", "min_sep_gru", "abs_jerk", "progress",
                "ade", "fde"):
        mean, low, high = bootstrap_mean_ci(per_scene[key], samples, seed)
        row[key], row[f"{key}_lo"], row[f"{key}_hi"] = mean, low, high
    return row


def _better(candidate: tuple, incumbent: tuple | None) -> bool:
    return incumbent is None or candidate < incumbent


def tune(pool: ScoredPool, method: str, cfg: Config, stats: dict, d_eval: float) -> tuple[dict, list[dict]]:
    sel_cfg = cfg.selection
    medoid_progress = outcomes(pool, select_medoid(pool.candidates), d_eval)["progress"].mean()
    floor = sel_cfg.progress_floor * medoid_progress
    if method == "geometric_cv":
        grid = [{"d_min_m": d, "ttc_s": t} for d, t in itertools.product(sel_cfg.geometric.d_min_grid_m,
                                                                           sel_cfg.geometric.ttc_grid_s)]
    else:
        g = sel_cfg.cost_grid
        grid = [{"lambda_R": r, "lambda_S": s, "lambda_P": p, "risk_margin_m": m}
                for r, s, p, m in itertools.product(g.lambda_R, g.lambda_S, g.lambda_P, g.risk_margin_m)]
    table, best, best_key, memo = [], None, None, {}
    for params in grid:
        result = outcomes(pool, select(pool, method, params, stats, sel_cfg.overlap_penalty, memo), d_eval)
        risk, jerk, progress = result["proxy_risk"].mean(), result["abs_jerk"].mean(), result["progress"].mean()
        feasible = progress >= floor
        table.append({**params, "proxy_risk": risk, "abs_jerk": jerk, "progress": progress, "feasible": feasible})
        key = (0 if feasible else 1, risk if feasible else -progress, jerk, -progress)
        if _better(key, best_key):
            best, best_key = params, key
    return best, table


@torch.no_grad()
def diffusion_quality(data: SplitData, candidates: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    tensors = WindowTensors(data, torch.device("cpu"))
    batch = tensors.batch(slice(0, len(tensors)))
    cands = torch.from_numpy(candidates)
    k_errors = min_of_k_errors(cands, batch["ego_fut"])
    cv = trajectory_ade_fde(ego_cv_forecast(batch, cfg.data.fut_len, cfg.data.dt), batch["ego_fut"])
    return {"min_ade": k_errors["min_ade"].numpy(), "min_fde": k_errors["min_fde"].numpy(),
            "mean_ade": k_errors["mean_ade"].numpy(), "diversity": diversity(cands).numpy(),
            "cv_ade": cv["ade"].numpy(), "cv_fde": cv["fde"].numpy()}


@torch.no_grad()
def forecaster_quality(data: SplitData, gru_forecast: np.ndarray, cfg: Config) -> dict:
    from .metrics import displacement_errors, horizon_errors

    tensors = WindowTensors(data, torch.device("cpu"))
    batch = tensors.batch(slice(0, len(tensors)))
    mask = batch["nbr_fut_mask"] & batch["nbr_valid"][:, :, None]
    gru = torch.from_numpy(gru_forecast)
    cv = neighbour_cv_forecast(batch, cfg.data.fut_len, cfg.data.dt)
    steps = tuple(s for s in (10, 20, 30) if s <= cfg.data.fut_len)
    out = {}
    for name, forecast in (("gru", gru), ("cv", cv)):
        errors = displacement_errors(forecast, batch["nbr_fut"], mask)
        out[f"{name}_ade"], out[f"{name}_fde"] = errors["ade"], errors["fde"]
        for step, value in horizon_errors(forecast, batch["nbr_fut"], mask, steps).items():
            out[f"{name}_error_{step * cfg.data.dt:.0f}s"] = value
    error_gru = torch.linalg.norm(gru - batch["nbr_fut"], dim=-1)
    error_cv = torch.linalg.norm(cv - batch["nbr_fut"], dim=-1)
    maskf = mask.float()
    count = maskf.sum(dim=(1, 2))
    keep = (count > 0).numpy()
    out["per_scene_gru_ade"] = ((error_gru * maskf).sum(dim=(1, 2)) / count.clamp_min(1)).numpy()[keep]
    out["per_scene_cv_ade"] = ((error_cv * maskf).sum(dim=(1, 2)) / count.clamp_min(1)).numpy()[keep]
    out["num_neighbour_steps"] = int(maskf.sum())
    return out


def ranking_quality(pool: ScoredPool, interaction_radius: float) -> dict[str, float]:
    recorded = pool.clear_rec.amin(-1).numpy()
    usable = np.isfinite(recorded).all(axis=1)
    interaction = usable & (np.where(np.isfinite(recorded), recorded, np.inf).min(axis=1) < interaction_radius)
    out = {"scenes_with_neighbours": int(usable.sum()), "interaction_scenes": int(interaction.sum())}
    for name, clearance in (("cv", pool.clear_cv), ("gru", pool.clear_gru)):
        predicted = clearance.amin(-1).numpy()
        predicted = np.where(np.isfinite(predicted), predicted, 1e6)
        for subset_name, subset in (("all", usable), ("interaction", interaction)):
            rho = spearman_per_scene(predicted[subset], recorded[subset]) if subset.any() else np.array([])
            out[f"spearman_{name}_{subset_name}"] = float(np.nanmean(rho)) if np.isfinite(rho).any() else float("nan")
            out[f"spearman_{name}_{subset_name}_defined"] = int(np.isfinite(rho).sum())
            out[f"_rho_{name}_{subset_name}"] = rho
    return out
