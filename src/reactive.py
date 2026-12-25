from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class IDMParams:
    a_max: float = 1.5
    b_comfort: float = 2.0
    b_max: float = 6.0
    s0: float = 2.0
    headway: float = 1.0
    delta: float = 4.0
    accel_cap: float = 2.0
    lateral_buffer: float = 0.3
    hard_brake: float = 3.0

    @classmethod
    def from_config(cls, cfg: dict) -> "IDMParams":
        return cls(**{k: float(v) for k, v in cfg.items()})


def forward_fill_path(future: torch.Tensor, mask: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    steps = future.shape[2]
    index = torch.arange(1, steps + 1, device=future.device).expand_as(mask)
    index = torch.where(mask, index, torch.zeros_like(index)).cummax(dim=-1).values
    full = torch.cat([start[:, :, None], future], dim=2)
    filled = torch.gather(full, 2, index[..., None].expand(-1, -1, -1, 2))
    return torch.cat([start[:, :, None], filled], dim=2)


def _take(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return torch.gather(values, -1, index[..., None]).squeeze(-1)


@torch.no_grad()
def simulate_reactive(ego_plan: torch.Tensor, batch: dict[str, torch.Tensor], dt: float,
                      params: IDMParams) -> dict[str, torch.Tensor]:
    nbr_hist = batch["nbr_hist"]
    hist_len = nbr_hist.shape[2]
    valid = batch["nbr_valid"]
    mask = batch["nbr_fut_mask"] & valid[:, :, None]
    start = nbr_hist[:, :, -1, :2]
    poly = forward_fill_path(batch["nbr_fut"], mask, start)
    seg = poly[:, :, 1:] - poly[:, :, :-1]
    seg_len = torch.linalg.norm(seg, dim=-1)
    arc = torch.cat([torch.zeros_like(seg_len[..., :1]), seg_len.cumsum(-1)], dim=-1)
    total = arc[..., -1]
    steps = seg.shape[2]
    rec_yaw = batch["nbr_yaw"][:, :, hist_len:hist_len + steps]
    speed0 = torch.linalg.norm(nbr_hist[:, :, -1, 2:4], dim=-1)
    v_cap = torch.maximum((seg_len / dt).amax(-1), speed0) + 0.5

    ego_full = torch.cat([torch.zeros_like(ego_plan[:, :1]), ego_plan], dim=1)
    ego_vel = torch.cat([batch["ego_hist"][:, -1:, 2:4], (ego_full[:, 1:-1] - ego_full[:, :-2]) / dt], dim=1)
    ego_size = batch["ego_size"]
    half_w = (batch["nbr_size"][..., 1] + ego_size[:, None, 1]) / 2 + params.lateral_buffer
    half_l = (batch["nbr_size"][..., 0] + ego_size[:, None, 0]) / 2
    sqrt_ab = 2.0 * (params.a_max * params.b_comfort) ** 0.5
    usable_seg = seg_len > 1e-3

    s = torch.zeros_like(total)
    v = speed0.clone()
    hard = torch.zeros_like(valid)
    affected = torch.zeros_like(valid)
    progress = []
    for t in range(1, steps + 1):
        ego = ego_full[:, t - 1]
        rel = ego[:, None, None, :] - poly[:, :, :-1]
        u = ((rel * seg).sum(-1) / seg_len.pow(2).clamp_min(1e-9)).clamp(0.0, 1.0)
        closest = poly[:, :, :-1] + u[..., None] * seg
        lateral = torch.linalg.norm(ego[:, None, None, :] - closest, dim=-1)
        lateral = lateral.masked_fill(~usable_seg, float("inf"))
        lateral_min, k = lateral.min(dim=-1)
        s_ego = _take(arc[..., :-1], k) + _take(u, k) * _take(seg_len, k)
        tangent = torch.gather(seg, 2, k[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        tangent = tangent / _take(seg_len, k).clamp_min(1e-6)[..., None]
        v_ego = (ego_vel[:, t - 1][:, None, :] * tangent).sum(-1)
        gap = s_ego - s - half_l
        conflict = valid & (lateral_min < half_w) & (s_ego > s) & (total > 1.0)

        delayed = s < arc[..., t - 1] - 1e-3
        v_free = ((arc[..., t] - s) / dt).clamp_min(0.0)
        v_free = torch.where(delayed, torch.minimum(v_free, torch.minimum(v + params.accel_cap * dt, v_cap)), v_free)
        s_star = (params.s0 + v * params.headway + v * (v - v_ego) / sqrt_ab).clamp_min(params.s0)
        a_idm = params.a_max * (1 - (v / v_cap) ** params.delta - (s_star / gap.clamp_min(0.1)) ** 2)
        v_follow = torch.maximum((v + a_idm * dt).clamp_min(0.0), (v - params.b_max * dt).clamp_min(0.0))
        slowed = conflict & (v_follow < v_free)
        v_new = torch.where(slowed, v_follow, v_free)
        affected |= slowed
        hard |= slowed & ((v_new - v) / dt < -params.hard_brake)
        s = torch.minimum(s + v_new * dt, total)
        v = v_new
        progress.append(s)

    s_all = torch.stack(progress, dim=-1)
    k = torch.searchsorted(arc[..., 1:].contiguous(), s_all.contiguous()).clamp(max=steps - 1)
    base = torch.gather(arc[..., :-1], -1, k)
    length = torch.gather(seg_len, -1, k)
    u = ((s_all - base) / length.clamp_min(1e-9)).clamp(0.0, 1.0)
    u = torch.where(length > 1e-9, u, torch.zeros_like(u))
    origin = torch.gather(poly[:, :, :-1], 2, k[..., None].expand(-1, -1, -1, 2))
    direction = torch.gather(seg, 2, k[..., None].expand(-1, -1, -1, 2))
    paths = origin + u[..., None] * direction
    yaw = torch.gather(rec_yaw, -1, k)
    return {"paths": paths, "yaw": yaw, "mask": mask, "hard_brake": hard.any(-1), "affected": affected.any(-1)}
