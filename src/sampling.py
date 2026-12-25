from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import savgol_filter

from .models.diffusion_unet import TrajectoryDiffusion


def ddim_timesteps(num_train_steps: int, num_steps: int, power: float = 1.0) -> list[int]:
    if not 1 <= num_steps <= num_train_steps:
        raise ValueError(f"num_steps must be in [1, {num_train_steps}], got {num_steps}")
    if num_steps == 1:
        return [0]
    grid = np.linspace(1.0, 0.0, num_steps) ** power * (num_train_steps - 1)
    steps = sorted({int(round(v)) for v in grid}, reverse=True)
    if len(steps) != num_steps or steps[0] != num_train_steps - 1 or steps[-1] != 0:
        raise ValueError(f"spacing power {power} gives repeated timesteps for {num_steps} steps")
    return steps


def circle_cover(center: torch.Tensor, yaw: torch.Tensor, length: torch.Tensor,
                 width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.stack([-length / 3.0, torch.zeros_like(length), length / 3.0], dim=-1)
    direction = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
    centres = center.unsqueeze(-2) + offsets.unsqueeze(-1) * direction.unsqueeze(-2)
    radius = torch.sqrt((length / 6.0) ** 2 + (width / 2.0) ** 2)
    return centres, radius


@dataclass
class RiskGuidance:
    paths: torch.Tensor
    yaw: torch.Tensor
    size: torch.Tensor
    mask: torch.Tensor
    ego_size: torch.Tensor
    margin: float
    step_size: float
    min_heading_step: float = 0.05
    smooth_sigma: float = 3.0

    def penalty(self, ego: torch.Tensor, num_samples: int) -> torch.Tensor:
        from .geometry import heading_from_path

        rep = lambda value: value.repeat_interleave(num_samples, dim=0)
        start = torch.zeros_like(ego[:, 0])
        yaw = heading_from_path(ego.detach(), start, torch.zeros_like(start[:, 0]), self.min_heading_step)
        size = rep(self.ego_size)
        ego_c, ego_r = circle_cover(ego, yaw, size[:, None, 0].expand_as(yaw), size[:, None, 1].expand_as(yaw))
        nbr_size = rep(self.size)
        nyaw = rep(self.yaw)
        nbr_c, nbr_r = circle_cover(rep(self.paths), nyaw, nbr_size[..., 0:1].expand_as(nyaw),
                                    nbr_size[..., 1:2].expand_as(nyaw))
        diff = ego_c[:, None, :, :, None, :] - nbr_c[:, :, :, None, :, :]
        dist = torch.sqrt((diff * diff).sum(-1) + 1e-6)
        gap = dist.amin(dim=(-1, -2)) - ego_r[:, None] - nbr_r
        hinge = torch.relu(self.margin - gap) ** 2
        return (hinge * rep(self.mask).to(hinge.dtype)).sum(dim=(1, 2))

    def apply(self, x0_m: torch.Tensor, num_samples: int) -> torch.Tensor:
        with torch.enable_grad():
            ego = x0_m.detach().float().requires_grad_(True)
            grad, = torch.autograd.grad(self.penalty(ego, num_samples).sum(), ego)
        if self.smooth_sigma > 0:
            grad = temporal_gaussian(grad, self.smooth_sigma)
        return x0_m - self.step_size * grad.to(x0_m.dtype)


def temporal_gaussian(values: torch.Tensor, sigma: float) -> torch.Tensor:
    half = int(3 * sigma)
    offsets = torch.arange(-half, half + 1, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    n, steps, channels = values.shape
    flat = values.transpose(1, 2).reshape(n * channels, 1, steps)
    flat = torch.nn.functional.pad(flat, (half, half), mode="replicate")
    return torch.nn.functional.conv1d(flat, kernel).reshape(n, channels, steps).transpose(1, 2)


@torch.no_grad()
def ddim_sample(model: TrajectoryDiffusion, batch: dict[str, torch.Tensor], num_samples: int, num_steps: int,
                generator: torch.Generator | None = None, guidance: RiskGuidance | None = None,
                amp: bool = False, noise: torch.Tensor | None = None, spacing_power: float = 1.0) -> torch.Tensor:
    sched = model.scheduler
    cond = model.condition(batch).float().repeat_interleave(num_samples, dim=0)
    batch_size = batch["ego_fut"].shape[0]
    shape = (batch_size * num_samples, model.fut_len, 2)
    if noise is None:
        x = torch.randn(shape, generator=generator, device=cond.device, dtype=torch.float32)
    else:
        x = noise.reshape(shape).to(cond.device, torch.float32)
    scale = model.normalizer.pos_std
    steps = ddim_timesteps(sched.num_steps, num_steps, spacing_power)
    use_amp = amp and cond.device.type == "cuda"
    for i, t in enumerate(steps):
        alpha_bar = sched.alpha_bar[t]
        alpha_prev = sched.alpha_bar[steps[i + 1]] if i + 1 < len(steps) else torch.ones_like(alpha_bar)
        timestep = torch.full((shape[0],), t, device=cond.device, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            eps = model.unet(x, timestep, cond)
        eps = eps.float()
        x0 = (x - (1 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        if model.clip_sample is not None:
            x0 = x0.clamp(-model.clip_sample, model.clip_sample)
        if guidance is not None:
            x0 = guidance.apply(x0 * scale, num_samples) / scale
        eps = (x - alpha_bar.sqrt() * x0) / (1 - alpha_bar).sqrt()
        x = alpha_prev.sqrt() * x0 + (1 - alpha_prev).sqrt() * eps
    return (x * scale).view(batch_size, num_samples, model.fut_len, 2)


HISTORY_PAD = 10


def smoothing_matrix(fut_len: int, window: int, polyorder: int = 3) -> torch.Tensor:
    n = HISTORY_PAD + fut_len
    if window == 0:
        full = np.eye(n)
    else:
        if window % 2 == 0 or window <= polyorder or window > 2 * HISTORY_PAD + 1:
            raise ValueError(f"invalid Savitzky-Golay window {window}")
        full = savgol_filter(np.eye(n), window, polyorder, axis=0, mode="interp")
    return torch.from_numpy(full[HISTORY_PAD:]).float()


def smooth_paths(paths: torch.Tensor, history_xy: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    hist = history_xy[:, -HISTORY_PAD:].to(paths.dtype)
    full = torch.cat([hist[:, None].expand(-1, paths.shape[1], -1, -1), paths], dim=2)
    return torch.einsum("fn,bknc->bkfc", matrix.to(paths.device, paths.dtype), full)
