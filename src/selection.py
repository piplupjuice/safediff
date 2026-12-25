from __future__ import annotations

from dataclasses import dataclass

import torch

from .geometry import heading_from_path, pairwise_clearance

BIG = 1.0e6


def _with_history(paths: torch.Tensor, history_xy: torch.Tensor, n_hist: int) -> torch.Tensor:
    hist = history_xy[:, -n_hist:]
    if paths.dim() == 4:
        hist = hist[:, None].expand(-1, paths.shape[1], -1, -1)
    return torch.cat([hist, paths], dim=-2)


def jerk_vectors(paths: torch.Tensor, history_xy: torch.Tensor, dt: float) -> torch.Tensor:
    full = _with_history(paths, history_xy, n_hist=3)
    return torch.diff(full, n=3, dim=-2) / dt ** 3


def mean_squared_jerk(paths: torch.Tensor, history_xy: torch.Tensor, dt: float) -> torch.Tensor:
    return jerk_vectors(paths, history_xy, dt).pow(2).sum(-1).mean(-1)


def mean_abs_jerk(paths: torch.Tensor, history_xy: torch.Tensor, dt: float) -> torch.Tensor:
    return torch.linalg.norm(jerk_vectors(paths, history_xy, dt), dim=-1).mean(-1)


def forward_progress(paths: torch.Tensor) -> torch.Tensor:
    return paths[..., -1, 0]


@dataclass
class ForecastGeometry:
    paths: torch.Tensor
    yaw: torch.Tensor
    size: torch.Tensor
    mask: torch.Tensor


def forecast_geometry(paths: torch.Tensor, batch: dict, min_heading_step: float) -> ForecastGeometry:
    last_pos = batch["nbr_hist"][:, :, -1, :2]
    yaw0 = batch["nbr_yaw"][:, :, batch["nbr_hist"].shape[2] - 1]
    yaw = heading_from_path(paths, last_pos, yaw0, min_heading_step)
    mask = batch["nbr_valid"][:, :, None].expand(-1, -1, paths.shape[2])
    return ForecastGeometry(paths, yaw, batch["nbr_size"], mask)


def recorded_geometry(batch: dict) -> ForecastGeometry:
    hist_len = batch["nbr_hist"].shape[2]
    mask = batch["nbr_fut_mask"] & batch["nbr_valid"][:, :, None]
    return ForecastGeometry(batch["nbr_fut"], batch["nbr_yaw"][:, :, hist_len:], batch["nbr_size"], mask)


def candidate_yaw(candidates: torch.Tensor, min_heading_step: float) -> torch.Tensor:
    start = torch.zeros(candidates.shape[:-2] + (2,), device=candidates.device, dtype=candidates.dtype)
    init = torch.zeros(candidates.shape[:-2], device=candidates.device, dtype=candidates.dtype)
    return heading_from_path(candidates, start, init, min_heading_step)


def pairwise_gaps(candidates: torch.Tensor, ego_size: torch.Tensor, others: ForecastGeometry,
                  min_heading_step: float) -> torch.Tensor:
    yaw = candidate_yaw(candidates, min_heading_step)
    return pairwise_clearance(candidates, yaw, ego_size, others.paths, others.yaw, others.size, others.mask)


def clearance_over_time(gaps: torch.Tensor) -> torch.Tensor:
    return gaps.amin(dim=2)


def time_to_collision(gaps: torch.Tensor, candidates: torch.Tensor, others: ForecastGeometry,
                      dt: float) -> torch.Tensor:
    gap = gaps
    zeros = torch.zeros_like(candidates[..., :1, :])
    ego_vel = torch.diff(torch.cat([zeros, candidates], dim=-2), dim=-2) / dt
    other_start = others.paths[..., :1, :] - (others.paths[..., 1:2, :] - others.paths[..., :1, :])
    other_vel = torch.diff(torch.cat([other_start, others.paths], dim=-2), dim=-2) / dt
    rel_pos = others.paths[:, None] - candidates[:, :, None]
    rel_vel = other_vel[:, None] - ego_vel[:, :, None]
    distance = torch.linalg.norm(rel_pos, dim=-1).clamp_min(1e-6)
    closing = -(rel_pos * rel_vel).sum(-1) / distance
    ttc = torch.where(closing > 1e-3, gap / closing.clamp_min(1e-3), torch.full_like(gap, float("inf")))
    ttc = torch.where(gap <= 0, torch.zeros_like(ttc), ttc)
    ttc = ttc.masked_fill(~others.mask[:, None], float("inf"))
    return ttc.amin(dim=(-1, -2))


def risk_from_clearance(clearance_t: torch.Tensor, margin: float, overlap_penalty: float) -> torch.Tensor:
    finite = torch.nan_to_num(clearance_t, posinf=BIG)
    penalty = torch.where(finite < margin, torch.exp((margin - finite) / margin) - 1.0,
                          torch.zeros_like(finite))
    overlap = (finite <= 0).any(dim=-1).to(finite.dtype)
    return penalty.mean(dim=-1) + overlap_penalty * overlap


def select_medoid(candidates: torch.Tensor) -> torch.Tensor:
    pairwise = torch.linalg.norm(candidates[:, :, None] - candidates[:, None], dim=-1).mean(-1)
    return pairwise.sum(-1).argmin(dim=-1)


def geometric_violation(min_clearance: torch.Tensor, ttc: torch.Tensor, d_min: float,
                        ttc_threshold: float) -> torch.Tensor:
    finite_clear = torch.nan_to_num(min_clearance, posinf=BIG)
    finite_ttc = torch.nan_to_num(ttc, posinf=BIG)
    return (torch.relu(d_min - finite_clear) / d_min) + (torch.relu(ttc_threshold - finite_ttc) / ttc_threshold)


def select_geometric(min_clearance: torch.Tensor, ttc: torch.Tensor, progress: torch.Tensor,
                     d_min: float, ttc_threshold: float) -> torch.Tensor:
    violation = geometric_violation(min_clearance, ttc, d_min, ttc_threshold)
    score = torch.where(violation <= 0, -progress, BIG + violation)
    return score.argmin(dim=-1)


@dataclass(frozen=True)
class CostWeights:
    lambda_R: float
    lambda_S: float
    lambda_P: float
    risk_margin_m: float


def total_cost(risk: torch.Tensor, smoothness: torch.Tensor, progress: torch.Tensor, weights: CostWeights,
               jerk_ref: float, progress_ref: float) -> torch.Tensor:
    return (weights.lambda_R * risk + weights.lambda_S * smoothness / jerk_ref
            - weights.lambda_P * progress / progress_ref)


def select_by_cost(risk: torch.Tensor, smoothness: torch.Tensor, progress: torch.Tensor,
                   weights: CostWeights, jerk_ref: float, progress_ref: float) -> torch.Tensor:
    return total_cost(risk, smoothness, progress, weights, jerk_ref, progress_ref).argmin(dim=-1)


def gather_candidate(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return values[torch.arange(values.shape[0], device=values.device), index]
