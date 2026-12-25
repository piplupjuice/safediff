from __future__ import annotations

import torch


def constant_velocity(last_position: torch.Tensor, last_velocity: torch.Tensor, horizon: int,
                      dt: float) -> torch.Tensor:
    steps = torch.arange(1, horizon + 1, device=last_position.device, dtype=last_position.dtype) * dt
    return last_position.unsqueeze(-2) + last_velocity.unsqueeze(-2) * steps[:, None]


def neighbour_cv_forecast(batch: dict[str, torch.Tensor], horizon: int, dt: float) -> torch.Tensor:
    last = batch["nbr_hist"][:, :, -1]
    forecast = constant_velocity(last[..., :2], last[..., 2:], horizon, dt)
    return forecast * batch["nbr_valid"][:, :, None, None].to(forecast.dtype)


def ego_cv_forecast(batch: dict[str, torch.Tensor], horizon: int, dt: float) -> torch.Tensor:
    last = batch["ego_hist"][:, -1]
    return constant_velocity(last[..., :2], last[..., 2:], horizon, dt)
