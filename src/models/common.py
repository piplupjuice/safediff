from __future__ import annotations

import torch
from torch import nn

FEATURES_PER_STEP = 5
STATIC_FEATURES = 2


class Normalizer(nn.Module):
    def __init__(self, pos_std: float, vel_std: float):
        super().__init__()
        self.register_buffer("pos_std", torch.tensor(float(pos_std)))
        self.register_buffer("vel_std", torch.tensor(float(vel_std)))

    def agent_features(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ego, nbr = batch["ego_hist"], batch["nbr_hist"]
        ego_valid = torch.ones_like(ego[..., :1])
        ego_feat = torch.cat([ego[..., :2] / self.pos_std, ego[..., 2:] / self.vel_std, ego_valid], dim=-1)
        nbr_valid = batch["nbr_hist_mask"].unsqueeze(-1).to(nbr.dtype)
        nbr_feat = torch.cat([nbr[..., :2] / self.pos_std, nbr[..., 2:] / self.vel_std, nbr_valid], dim=-1)
        nbr_feat = nbr_feat * nbr_valid
        features = torch.cat([ego_feat.unsqueeze(1), nbr_feat], dim=1)
        agent_mask = torch.cat([torch.ones_like(batch["nbr_valid"][:, :1]), batch["nbr_valid"]], dim=1)
        static = torch.cat([batch["ego_size"].unsqueeze(1), batch["nbr_size"]], dim=1) / 5.0
        static = static * agent_mask.unsqueeze(-1).to(static.dtype)
        return features, agent_mask, static
