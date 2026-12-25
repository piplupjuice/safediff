from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from .config import Config
from .geometry import rotate_vectors_to_ego, to_ego_frame, wrap_angle
from .selection import forward_progress, mean_squared_jerk

SPLITS = ("train", "val", "test")
REQUIRED_COLUMNS = ("track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy",
                    "psi_rad", "length", "width")
AGENT_TYPES = ("car", "truck", "bus", "motorcycle", "bicycle", "other")


def agent_type_code(name: str) -> int:
    return AGENT_TYPES.index(name) if name in AGENT_TYPES else AGENT_TYPES.index("other")


@dataclass(frozen=True)
class Recording:
    location: str
    path: Path

    @property
    def recording_id(self) -> str:
        return f"{self.location}/{self.path.stem}"


def discover_recordings(raw_dir: Path) -> list[Recording]:
    files = sorted(p for p in Path(raw_dir).rglob("vehicle_tracks_*.csv") if "__MACOSX" not in p.parts)
    if not files:
        raise FileNotFoundError(f"No vehicle_tracks_*.csv files found below {raw_dir}")
    unique: dict[str, Recording] = {}
    for path in files:
        recording = Recording(path.parent.name, path)
        unique.setdefault(recording.recording_id, recording)
    return list(unique.values())


def split_recordings(recordings: list[Recording], fractions: dict[str, float], seed: int) -> dict[str, str]:
    by_location: dict[str, list[str]] = defaultdict(list)
    for recording in recordings:
        by_location[recording.location].append(recording.recording_id)
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for location in sorted(by_location):
        ids = sorted(by_location[location])
        order = [ids[i] for i in rng.permutation(len(ids))]
        n = len(order)
        n_val = max(1, int(round(fractions["val"] * n))) if n >= 3 else 0
        n_test = max(1, int(round(fractions["test"] * n))) if n >= 3 else 0
        for i, recording_id in enumerate(order):
            assignment[recording_id] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return assignment


def read_tracks(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    frame = frame.drop_duplicates(["track_id", "frame_id"]).sort_values(["track_id", "frame_id"])
    return frame.reset_index(drop=True)


def enumerate_windows(frame: pd.DataFrame, ego_types: set[str], hist_len: int, fut_len: int,
                      stride: int) -> tuple[np.ndarray, np.ndarray]:
    track = frame["track_id"].to_numpy()
    frame_id = frame["frame_id"].to_numpy()
    new_run = np.ones(len(frame), dtype=bool)
    new_run[1:] = (track[1:] != track[:-1]) | (frame_id[1:] != frame_id[:-1] + 1)
    starts = np.flatnonzero(new_run)
    lengths = np.diff(np.append(starts, len(frame)))
    is_ego_type = frame["agent_type"].to_numpy()[starts]
    window = hist_len + fut_len
    track_out, t0_out = [], []
    for start, length, agent_type in zip(starts, lengths, is_ego_type):
        if length < window or agent_type not in ego_types:
            continue
        offsets = np.arange(0, length - window + 1, stride)
        track_out.append(np.full(len(offsets), track[start]))
        t0_out.append(frame_id[start] + offsets + hist_len - 1)
    if not track_out:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(track_out).astype(np.int64), np.concatenate(t0_out).astype(np.int64)


@dataclass
class TrackTable:
    track_ids: np.ndarray
    type_codes: np.ndarray
    size: np.ndarray
    first_frame: int
    pos: np.ndarray
    vel: np.ndarray
    yaw: np.ndarray
    valid: np.ndarray

    def row(self, track_id: int) -> int:
        return int(np.searchsorted(self.track_ids, track_id))


def build_track_table(frame: pd.DataFrame, default_size: tuple[float, float]) -> TrackTable:
    track_ids, track_index = np.unique(frame["track_id"].to_numpy(), return_inverse=True)
    first = int(frame["frame_id"].min())
    frame_index = frame["frame_id"].to_numpy() - first
    n_agents, n_frames = len(track_ids), int(frame_index.max()) + 1
    pos = np.zeros((n_agents, n_frames, 2))
    vel = np.zeros((n_agents, n_frames, 2), dtype=np.float32)
    yaw = np.zeros((n_agents, n_frames), dtype=np.float32)
    valid = np.zeros((n_agents, n_frames), dtype=bool)
    pos[track_index, frame_index] = frame[["x", "y"]].to_numpy()
    vel[track_index, frame_index] = frame[["vx", "vy"]].to_numpy()
    yaw[track_index, frame_index] = frame["psi_rad"].to_numpy()
    valid[track_index, frame_index] = True

    per_track = frame.groupby("track_id").agg(length=("length", "median"), width=("width", "median"),
                                              agent_type=("agent_type", "first")).loc[track_ids]
    size = per_track[["length", "width"]].to_numpy(dtype=np.float32)
    bad = ~np.isfinite(size) | (size <= 0)
    size[:, 0][bad[:, 0]] = default_size[0]
    size[:, 1][bad[:, 1]] = default_size[1]
    codes = np.array([agent_type_code(t) for t in per_track["agent_type"]], dtype=np.int8)
    return TrackTable(track_ids, codes, size, first, pos, vel, yaw, valid)


def build_windows(table: TrackTable, ego_tracks: np.ndarray, t0_frames: np.ndarray,
                  data_cfg: Config) -> dict[str, np.ndarray]:
    hist, fut, max_nbr = data_cfg.hist_len, data_cfg.fut_len, data_cfg.max_neighbors
    radius = data_cfg.neighbor_radius_m
    n, steps = len(ego_tracks), hist + fut

    ego_pos = np.zeros((n, steps, 2))
    ego_vel = np.zeros((n, steps, 2), dtype=np.float32)
    ego_yaw = np.zeros((n, steps), dtype=np.float32)
    ego_size = np.zeros((n, 2), dtype=np.float32)
    nbr_pos = np.zeros((n, max_nbr, steps, 2))
    nbr_vel = np.zeros((n, max_nbr, steps, 2), dtype=np.float32)
    nbr_yaw = np.zeros((n, max_nbr, steps), dtype=np.float32)
    nbr_mask = np.zeros((n, max_nbr, steps), dtype=bool)
    nbr_size = np.zeros((n, max_nbr, 2), dtype=np.float32)
    nbr_type = np.full((n, max_nbr), -1, dtype=np.int8)
    nbr_valid = np.zeros((n, max_nbr), dtype=bool)

    for w, (track_id, t0_frame) in enumerate(zip(ego_tracks, t0_frames)):
        ego = table.row(track_id)
        t0 = int(t0_frame) - table.first_frame
        frames = np.arange(t0 - hist + 1, t0 + fut + 1)
        if not table.valid[ego, frames].all():
            raise RuntimeError(f"Ego track {track_id} is not continuous around frame {t0_frame}")
        ego_pos[w], ego_vel[w], ego_yaw[w] = table.pos[ego, frames], table.vel[ego, frames], table.yaw[ego, frames]
        ego_size[w] = table.size[ego]

        present = np.flatnonzero(table.valid[:, t0])
        present = present[present != ego]
        distance = np.linalg.norm(table.pos[present, t0] - table.pos[ego, t0], axis=1)
        inside = distance <= radius
        present, distance = present[inside], distance[inside]
        chosen = present[np.argsort(distance, kind="stable")[:max_nbr]]
        k = len(chosen)
        if k == 0:
            continue
        index = (chosen[:, None], frames[None, :])
        nbr_pos[w, :k], nbr_vel[w, :k], nbr_yaw[w, :k] = table.pos[index], table.vel[index], table.yaw[index]
        nbr_mask[w, :k] = table.valid[index]
        nbr_size[w, :k], nbr_type[w, :k], nbr_valid[w, :k] = table.size[chosen], table.type_codes[chosen], True

    origin = ego_pos[:, hist - 1].copy()
    origin_yaw = ego_yaw[:, hist - 1].astype(np.float64)
    ego_xy = to_ego_frame(ego_pos, origin, origin_yaw)
    ego_v = rotate_vectors_to_ego(ego_vel.astype(np.float64), origin_yaw)
    nbr_xy = to_ego_frame(nbr_pos, origin, origin_yaw)
    nbr_v = rotate_vectors_to_ego(nbr_vel.astype(np.float64), origin_yaw)
    nbr_xy[~nbr_mask], nbr_v[~nbr_mask] = 0.0, 0.0
    rel_nbr_yaw = np.where(nbr_mask, wrap_angle(nbr_yaw - origin_yaw[:, None, None]), 0.0)
    speed = np.linalg.norm(ego_vel, axis=-1)

    return {
        "ego_hist": np.concatenate([ego_xy[:, :hist], ego_v[:, :hist]], axis=-1).astype(np.float32),
        "ego_fut": ego_xy[:, hist:].astype(np.float32),
        "ego_yaw": wrap_angle(ego_yaw - origin_yaw[:, None]).astype(np.float32),
        "ego_size": ego_size,
        "nbr_hist": np.concatenate([nbr_xy[:, :, :hist], nbr_v[:, :, :hist]], axis=-1).astype(np.float32),
        "nbr_hist_mask": nbr_mask[:, :, :hist],
        "nbr_fut": nbr_xy[:, :, hist:].astype(np.float32),
        "nbr_fut_mask": nbr_mask[:, :, hist:],
        "nbr_yaw": rel_nbr_yaw.astype(np.float32),
        "nbr_size": nbr_size,
        "nbr_valid": nbr_valid,
        "nbr_type": nbr_type,
        "origin": np.concatenate([origin, origin_yaw[:, None]], axis=1),
        "is_moving": speed.max(axis=1) > data_cfg.moving_speed_threshold,
    }


def compute_stats(train: dict[str, np.ndarray], dt: float) -> dict[str, float]:
    positions = [train["ego_hist"][..., :2].reshape(-1, 2), train["ego_fut"].reshape(-1, 2),
                 train["nbr_hist"][..., :2][train["nbr_hist_mask"]], train["nbr_fut"][train["nbr_fut_mask"]]]
    velocities = [train["ego_hist"][..., 2:].reshape(-1, 2), train["nbr_hist"][..., 2:][train["nbr_hist_mask"]]]
    moving = train["is_moving"] if train["is_moving"].any() else np.ones_like(train["is_moving"])
    fut = torch.from_numpy(train["ego_fut"][moving])
    hist_xy = torch.from_numpy(train["ego_hist"][moving][..., :2])
    jerk = mean_squared_jerk(fut, hist_xy, dt).numpy()
    progress = forward_progress(fut).numpy()
    return {
        "pos_std": float(np.concatenate(positions).std()),
        "vel_std": float(np.concatenate(velocities).std()),
        "jerk_ref": float(max(np.median(jerk), 1e-3)),
        "progress_ref": float(max(np.median(progress), 1e-3)),
        "num_train_windows": int(len(train["ego_fut"])),
    }


def _cap_windows(candidates: dict[str, list[tuple[str, np.ndarray, np.ndarray]]], cap: int | None,
                 rng: np.random.Generator) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    if not cap:
        return candidates
    total = sum(len(tracks) for _, tracks, _ in candidates["__all__"])
    scale = min(1.0, cap / max(1, total))
    kept = []
    for split in SPLITS:
        entries = [(rid, tr, t0) for rid, tr, t0 in candidates["__all__"] if candidates["__split__"][rid] == split]
        flat = [(rid, i) for rid, tr, _ in entries for i in range(len(tr))]
        n_keep = int(round(len(flat) * scale))
        if n_keep == 0:
            continue
        chosen = rng.choice(len(flat), size=n_keep, replace=False)
        by_recording: dict[str, list[int]] = defaultdict(list)
        for c in np.sort(chosen):
            rid, i = flat[c]
            by_recording[rid].append(i)
        lookup = {rid: (tr, t0) for rid, tr, t0 in entries}
        for rid, idx in by_recording.items():
            tr, t0 = lookup[rid]
            kept.append((rid, tr[idx], t0[idx]))
    return {"__all__": kept, "__split__": candidates["__split__"]}


def prepare_dataset(cfg: Config, raw_dir: Path, out_dir: Path,
                    log: Callable[[str], None] = print) -> dict:
    data_cfg = cfg.data
    recordings = discover_recordings(raw_dir)
    split_of = split_recordings(recordings, data_cfg.split_fractions, cfg.seed)
    log(f"Found {len(recordings)} recordings in {len({r.location for r in recordings})} locations")

    per_location: dict[str, dict] = defaultdict(lambda: {"__all__": [], "__split__": split_of})
    ego_types = set(data_cfg.ego_agent_types)
    for recording in recordings:
        frame = read_tracks(recording.path)
        tracks, t0s = enumerate_windows(frame, ego_types, data_cfg.hist_len, data_cfg.fut_len,
                                        data_cfg.window_stride)
        per_location[recording.location]["__all__"].append((recording.recording_id, tracks, t0s))
    available = {loc: sum(len(t) for _, t, _ in v["__all__"]) for loc, v in per_location.items()}

    rng = np.random.default_rng(cfg.seed)
    by_id = {r.recording_id: r for r in recordings}
    locations = sorted(per_location)
    recording_ids = sorted(by_id)
    parts: dict[str, list[dict[str, np.ndarray]]] = {split: [] for split in SPLITS}
    default_size = (data_cfg.default_length_m, data_cfg.default_width_m)
    for location in locations:
        capped = _cap_windows(per_location[location], data_cfg.max_windows_per_location, rng)
        for recording_id, tracks, t0s in capped["__all__"]:
            if len(tracks) == 0:
                continue
            table = build_track_table(read_tracks(by_id[recording_id].path), default_size)
            arrays = build_windows(table, tracks, t0s, data_cfg)
            arrays["location_idx"] = np.full(len(tracks), locations.index(location), dtype=np.int16)
            arrays["recording_idx"] = np.full(len(tracks), recording_ids.index(recording_id), dtype=np.int32)
            arrays["track_id"] = tracks.astype(np.int32)
            arrays["t0_frame"] = t0s.astype(np.int32)
            parts[split_of[recording_id]].append(arrays)
        log(f"  {location:<26} available={available[location]:>7}")

    out_dir.mkdir(parents=True, exist_ok=True)
    merged = {split: {key: np.concatenate([p[key] for p in parts[split]]) for key in parts[split][0]}
              for split in SPLITS if parts[split]}
    missing = [split for split in SPLITS if split not in merged]
    if missing:
        raise RuntimeError(f"No windows for split(s) {missing}; need >= 3 recordings per location")
    stats = compute_stats(merged["train"], data_cfg.dt)
    for split, arrays in merged.items():
        np.savez_compressed(out_dir / f"{split}.npz", locations=np.array(locations),
                            recordings=np.array(recording_ids), **arrays)

    summary = _summarise(merged, locations, split_of, available)
    return {"stats": stats, "summary": summary, "splits": split_of, "locations": locations}


def _summarise(merged: dict, locations: list[str], split_of: dict[str, str], available: dict[str, int]) -> dict:
    rows = []
    for i, location in enumerate(locations):
        row = {"location": location, "windows_available": available[location]}
        for split in SPLITS:
            in_split = merged[split]["location_idx"] == i
            row[f"{split}_windows"] = int(in_split.sum())
            row[f"{split}_recordings"] = sum(1 for rid, s in split_of.items()
                                             if s == split and rid.split("/")[0] == location)
        rows.append(row)
    totals = {split: int(len(merged[split]["ego_fut"])) for split in SPLITS}
    neighbours = {split: float(merged[split]["nbr_valid"].sum(1).mean()) for split in SPLITS}
    moving = {split: float(merged[split]["is_moving"].mean()) for split in SPLITS}
    return {"per_location": rows, "windows": totals, "mean_neighbours": neighbours, "moving_share": moving}
