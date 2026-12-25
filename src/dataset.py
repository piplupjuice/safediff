from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .utils import load_json

MODEL_KEYS = ("ego_hist", "ego_fut", "ego_yaw", "ego_size", "nbr_hist", "nbr_hist_mask", "nbr_fut",
              "nbr_fut_mask", "nbr_yaw", "nbr_size", "nbr_valid")
META_KEYS = ("location_idx", "recording_idx", "track_id", "t0_frame", "origin", "is_moving", "nbr_type")


@dataclass
class SplitData:
    arrays: dict[str, np.ndarray]
    locations: list[str]
    recordings: list[str]

    def __len__(self) -> int:
        return len(self.arrays["ego_fut"])

    def subset(self, index: np.ndarray) -> "SplitData":
        return SplitData({k: v[index] for k, v in self.arrays.items()}, self.locations, self.recordings)

    @property
    def location_names(self) -> np.ndarray:
        return np.asarray(self.locations)[self.arrays["location_idx"]]


def subset_split(data, max_scenes: int):
    if max_scenes <= 0 or len(data) <= max_scenes:
        return data
    return data.subset(np.linspace(0, len(data) - 1, max_scenes).round().astype(int))


def load_split(processed_dir: Path, split: str) -> SplitData:
    path = Path(processed_dir) / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found - run scripts/1_data/prepare_data.py first")
    with np.load(path) as data:
        arrays = {key: data[key] for key in MODEL_KEYS + META_KEYS}
        locations, recordings = data["locations"].tolist(), data["recordings"].tolist()
    return SplitData(arrays, locations, recordings)


def load_stats(processed_dir: Path) -> dict[str, float]:
    return load_json(Path(processed_dir) / "stats.json")


class WindowTensors:
    def __init__(self, data: SplitData, device: torch.device):
        self.device = device
        self.tensors = {key: torch.from_numpy(data.arrays[key]).to(device) for key in MODEL_KEYS}

    def __len__(self) -> int:
        return self.tensors["ego_fut"].shape[0]

    def batch(self, index: torch.Tensor | np.ndarray | slice) -> dict[str, torch.Tensor]:
        if isinstance(index, np.ndarray):
            index = torch.from_numpy(index)
        if isinstance(index, torch.Tensor):
            index = index.to(self.device)
        return {key: value[index] for key, value in self.tensors.items()}

    def iterate(self, batch_size: int, shuffle: bool = False,
                generator: torch.Generator | None = None) -> Iterator[dict[str, torch.Tensor]]:
        n = len(self)
        order = torch.randperm(n, generator=generator).to(self.device) if shuffle else None
        for start in range(0, n, batch_size):
            if order is None:
                yield self.batch(slice(start, min(start + batch_size, n)))
            else:
                yield self.batch(order[start:start + batch_size])
