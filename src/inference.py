from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import Config
from .dataset import WindowTensors
from .models.diffusion_unet import TrajectoryDiffusion
from .models.gru_world_model import GRUWorldModel


def cache_path(cache_dir: Path, seed: int, split: str) -> Path:
    return cache_dir / f"seed{seed}_{split}.npz"


def build_diffusion(cfg: Config, stats: dict) -> TrajectoryDiffusion:
    return TrajectoryDiffusion(cfg.diffusion.to_dict(), cfg.data.hist_len, cfg.data.fut_len,
                               stats["pos_std"], stats["vel_std"])


def build_gru(cfg: Config, stats: dict) -> GRUWorldModel:
    return GRUWorldModel(cfg.gru.to_dict(), cfg.data.fut_len, cfg.data.dt, stats["pos_std"], stats["vel_std"])


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    meta = checkpoint["meta"]
    if meta["kind"] == "diffusion":
        model = TrajectoryDiffusion(meta["model_cfg"], meta["hist_len"], meta["fut_len"], meta["pos_std"],
                                    meta["vel_std"])
    elif meta["kind"] == "gru":
        model = GRUWorldModel(meta["model_cfg"], meta["fut_len"], meta["dt"], meta["pos_std"], meta["vel_std"])
    else:
        raise ValueError(f"Unknown model kind {meta['kind']}")
    model.load_state_dict(checkpoint.get("ema_model") or checkpoint["model"])
    return model.to(device).eval()


def batch_generator(base_seed: int, batch_index: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(base_seed * 100003 + batch_index)
    return generator


@torch.no_grad()
def sample_candidates(model: TrajectoryDiffusion, data: WindowTensors, num_samples: int, batch_size: int,
                      base_seed: int) -> np.ndarray:
    out = []
    for b, start in enumerate(range(0, len(data), batch_size)):
        batch = data.batch(slice(start, min(start + batch_size, len(data))))
        candidates, _ = model.sample(batch, num_samples, batch_generator(base_seed, b, data.device))
        out.append(candidates.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def sample_scene_with_intermediates(model: TrajectoryDiffusion, data: WindowTensors, scene: int, num_samples: int,
                                    batch_size: int, base_seed: int,
                                    keep_steps: list[int]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    b = scene // batch_size
    start = b * batch_size
    batch = data.batch(slice(start, min(start + batch_size, len(data))))
    candidates, kept = model.sample(batch, num_samples, batch_generator(base_seed, b, data.device), keep_steps)
    local = scene - start
    return candidates[local].cpu().numpy(), {t: v[local].cpu().numpy() for t, v in kept.items()}


@torch.no_grad()
def forecast_neighbours(model: GRUWorldModel, data: WindowTensors, batch_size: int) -> np.ndarray:
    out = [model(batch).float().cpu().numpy() for batch in data.iterate(batch_size)]
    return np.concatenate(out)
