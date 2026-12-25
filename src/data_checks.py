from __future__ import annotations

import numpy as np
import torch

from .config import Config
from .dataset import SplitData, WindowTensors
from .selection import clearance_over_time, pairwise_gaps, recorded_geometry


class DataCheckError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataCheckError(message)


@torch.no_grad()
def run_data_checks(splits: dict[str, SplitData], cfg: Config, max_windows: int = 5000) -> dict:
    report: dict = {}
    hist = cfg.data.hist_len

    recordings = {name: set(np.unique(d.arrays["recording_idx"]).tolist()) for name, d in splits.items()}
    _require(not (recordings["train"] & recordings["val"]), "train/val share a recording")
    _require(not (recordings["train"] & recordings["test"]), "train/test share a recording")
    _require(not (recordings["val"] & recordings["test"]), "val/test share a recording")
    report["recordings_per_split"] = {k: len(v) for k, v in recordings.items()}

    for name, data in splits.items():
        a = data.arrays
        origin_error = float(np.abs(a["ego_hist"][:, -1, :2]).max())
        _require(origin_error < 1e-3, f"{name}: ego not at origin at t0 (max {origin_error:.2e} m)")
        moving = np.linalg.norm(a["ego_hist"][:, -1, 2:], axis=1) > 2.0
        heading = np.abs(np.arctan2(a["ego_hist"][moving, -1, 3], a["ego_hist"][moving, -1, 2]))
        _require(len(heading) == 0 or np.median(heading) < 0.05,
                 f"{name}: ego velocity at t0 not along +x (median {np.median(heading):.3f} rad)")

        padded_hist = ~a["nbr_hist_mask"]
        _require(np.all(a["nbr_hist"][padded_hist] == 0), f"{name}: padded neighbour history not zero")
        _require(np.all(a["nbr_fut"][~a["nbr_fut_mask"]] == 0), f"{name}: padded neighbour future not zero")
        valid = a["nbr_valid"]
        _require(np.all(a["nbr_hist_mask"][..., -1] == valid), f"{name}: neighbours must be present at t0")
        dist = np.linalg.norm(a["nbr_hist"][:, :, -1, :2], axis=-1)
        _require(np.all(dist[valid] <= cfg.data.neighbor_radius_m + 1e-3), f"{name}: neighbour beyond radius")
        sorted_ok = all(np.all(np.diff(d[v]) >= -1e-4) for d, v in zip(dist[:2000], valid[:2000]))
        _require(sorted_ok, f"{name}: neighbours not sorted by distance")
        slot_order_ok = np.all(valid[:, 1:] <= valid[:, :-1])
        _require(bool(slot_order_ok), f"{name}: padded neighbour slots must come last")

        positions = np.concatenate([a["ego_hist"][:, :, :2], a["ego_fut"]], axis=1)
        finite_diff = np.diff(positions[:, :hist], axis=1) / cfg.data.dt
        mean_vel = 0.5 * (a["ego_hist"][:, 1:, 2:] + a["ego_hist"][:, :-1, 2:])
        velocity_gap = np.linalg.norm(finite_diff - mean_vel, axis=-1)

        sample = np.random.default_rng(0).choice(len(data), size=min(max_windows, len(data)), replace=False)
        tensors = WindowTensors(data.subset(np.sort(sample)), torch.device("cpu"))
        gaps = []
        for start in range(0, len(tensors), 500):
            batch = tensors.batch(slice(start, start + 500))
            clearance = clearance_over_time(pairwise_gaps(batch["ego_fut"][:, None], batch["ego_size"],
                                                          recorded_geometry(batch), cfg.selection.min_heading_step_m))
            gaps.append(clearance[:, 0].amin(-1))
        min_gap = torch.cat(gaps).numpy()
        has_nbr = np.isfinite(min_gap)
        report[name] = {
            "windows": len(data),
            "moving_share": float(a["is_moving"].mean()),
            "mean_neighbours": float(valid.sum(1).mean()),
            "neighbour_count_histogram": np.bincount(valid.sum(1), minlength=cfg.data.max_neighbors + 1).tolist(),
            "velocity_vs_position_median_error_mps": float(np.median(velocity_gap)),
            "velocity_vs_position_p99_error_mps": float(np.quantile(velocity_gap, 0.99)),
            "recorded_ego_overlap_rate": float((min_gap[has_nbr] <= 0).mean()) if has_nbr.any() else 0.0,
            "recorded_ego_gap_below_1m_rate": float((min_gap[has_nbr] < 1.0).mean()) if has_nbr.any() else 0.0,
            "recorded_ego_median_min_gap_m": float(np.median(min_gap[has_nbr])) if has_nbr.any() else None,
        }
    return report
