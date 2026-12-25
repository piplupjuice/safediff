from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ConformalModel:
    sigma: np.ndarray
    quantiles: dict[float, float]
    n_scale: int
    n_calibration: int

    def radii(self, alpha: float) -> np.ndarray:
        return self.quantiles[alpha] * self.sigma


def agent_errors(forecast: torch.Tensor, batch: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
    mask = (batch["nbr_fut_mask"] & batch["nbr_valid"][:, :, None]).cpu().numpy()
    error = torch.linalg.norm(forecast.float() - batch["nbr_fut"].float(), dim=-1).cpu().numpy()
    error = np.where(mask, error, np.nan)
    keep = mask.any(-1)
    scene = np.broadcast_to(np.arange(mask.shape[0])[:, None], keep.shape)
    return error[keep], scene[keep]


def scores(errors: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nanmax(errors / sigma[None], axis=1)


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    if alpha >= 1:
        return 0.0
    values = np.sort(values[np.isfinite(values)])
    n = len(values)
    if n == 0:
        raise ValueError("no calibration scores")
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(values[min(rank, n) - 1]) if rank <= n else float("inf")


def fit_conformal(errors: np.ndarray, recording: np.ndarray, alphas: list[float]) -> ConformalModel:
    half = (recording % 2) == 0
    if half.all() or (~half).all():
        half = np.arange(len(recording)) % 2 == 0
    sigma = np.nanmean(errors[half], axis=0)
    sigma = np.where(np.isfinite(sigma), sigma, np.nanmean(errors, axis=0))
    sigma = np.maximum(sigma, 1e-3)
    calib = scores(errors[~half], sigma)
    return ConformalModel(sigma=sigma, quantiles={a: conformal_quantile(calib, a) for a in alphas},
                          n_scale=int(half.sum()), n_calibration=int((~half).sum()))


def empirical_coverage(model: ConformalModel, errors: np.ndarray, alpha: float) -> float:
    return float((scores(errors, model.sigma) <= model.quantiles[alpha]).mean())
