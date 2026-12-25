from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata


def displacement_errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                        reduce: bool = True) -> dict:
    error = torch.linalg.norm(prediction - target, dim=-1)
    maskf = mask.to(error.dtype)
    final_valid = mask[..., -1].to(error.dtype)
    out = {"ade_sum": float((error * maskf).sum()), "ade_count": float(maskf.sum()),
           "fde_sum": float((error[..., -1] * final_valid).sum()), "fde_count": float(final_valid.sum())}
    if not reduce:
        return out
    return {"ade": out["ade_sum"] / max(out["ade_count"], 1.0), "fde": out["fde_sum"] / max(out["fde_count"], 1.0)}


def per_scene_neighbour_errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict:
    error = torch.linalg.norm(prediction - target, dim=-1)
    maskf = mask.to(error.dtype)
    counts = maskf.sum(dim=(1, 2))
    ade = (error * maskf).sum(dim=(1, 2)) / counts.clamp_min(1)
    return {"ade": torch.where(counts > 0, ade, torch.full_like(ade, float("nan")))}


def horizon_errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                   steps: tuple[int, ...]) -> dict:
    error = torch.linalg.norm(prediction - target, dim=-1)
    out = {}
    for step in steps:
        valid = mask[..., step - 1]
        out[step] = float(error[..., step - 1][valid].mean()) if valid.any() else float("nan")
    return out


def min_of_k_errors(candidates: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    error = torch.linalg.norm(candidates - target[:, None], dim=-1)
    ade = error.mean(-1)
    return {"min_ade": ade.amin(-1), "min_fde": error[..., -1].amin(-1), "mean_ade": ade.mean(-1)}


def trajectory_ade_fde(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    error = torch.linalg.norm(prediction - target, dim=-1)
    return {"ade": error.mean(-1), "fde": error[..., -1]}


def diversity(candidates: torch.Tensor) -> torch.Tensor:
    k = candidates.shape[1]
    pairwise = torch.linalg.norm(candidates[:, :, None] - candidates[:, None], dim=-1).mean(-1)
    return pairwise.sum(dim=(1, 2)) / (k * (k - 1))


def spearman_per_scene(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    rank_p = rankdata(predicted, axis=1)
    rank_a = rankdata(actual, axis=1)
    rank_p = rank_p - rank_p.mean(axis=1, keepdims=True)
    rank_a = rank_a - rank_a.mean(axis=1, keepdims=True)
    denominator = np.sqrt((rank_p ** 2).sum(1) * (rank_a ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (rank_p * rank_a).sum(1) / denominator
    rho[denominator == 0] = np.nan
    return rho


def bootstrap_mean_ci(values: np.ndarray, samples: int, seed: int, alpha: float = 0.05) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 250):
        index = rng.integers(0, len(values), size=(min(250, samples - start), len(values)))
        means.append(values[index].mean(axis=1))
    means = np.concatenate(means)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, samples: int, seed: int,
                        alpha: float = 0.05) -> tuple[float, float, float]:
    keep = np.isfinite(a) & np.isfinite(b)
    return bootstrap_mean_ci((a - b)[keep], samples, seed, alpha)
