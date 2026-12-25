from __future__ import annotations

import torch
from torch import nn

from .common import FEATURES_PER_STEP, STATIC_FEATURES, Normalizer


class GRUWorldModel(nn.Module):
    def __init__(self, model_cfg: dict, fut_len: int, dt: float, pos_std: float, vel_std: float):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.fut_len, self.dt = fut_len, dt
        embed, hidden, inter = model_cfg["input_embed_dim"], model_cfg["hidden_dim"], model_cfg["interaction_dim"]
        self.normalizer = Normalizer(pos_std, vel_std)
        self.input_embed = nn.Sequential(nn.Linear(FEATURES_PER_STEP, embed), nn.ReLU())
        self.encoder = nn.GRU(embed, hidden, batch_first=True)
        self.interaction = nn.Sequential(nn.Linear(4 + hidden + STATIC_FEATURES, inter), nn.ReLU(),
                                         nn.Linear(inter, inter), nn.ReLU())
        self.init_hidden = nn.Sequential(nn.Linear(hidden + inter + STATIC_FEATURES, hidden), nn.Tanh())
        self.context = nn.Sequential(nn.Linear(hidden + inter + STATIC_FEATURES, embed), nn.ReLU())
        self.decoder = nn.GRUCell(2 + embed, hidden)
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        features, agent_mask, static = self.normalizer.agent_features(batch)
        b, a, h, _ = features.shape
        m = a - 1
        _, final = self.encoder(self.input_embed(features.reshape(b * a, h, FEATURES_PER_STEP)))
        encoding = final[-1].reshape(b, a, -1)

        position, velocity = features[:, :, -1, :2], features[:, :, -1, 2:4]
        relative = torch.cat([position[:, None] - position[:, :, None],
                              velocity[:, None] - velocity[:, :, None]], dim=-1)
        pair_input = torch.cat([relative, encoding[:, None].expand(b, a, a, -1),
                                static[:, None].expand(b, a, a, -1)], dim=-1)
        pair_mask = agent_mask[:, None, :] & agent_mask[:, :, None]
        pair_mask = pair_mask & ~torch.eye(a, dtype=torch.bool, device=features.device)[None]
        pair_feat = self.interaction(pair_input).masked_fill(~pair_mask[..., None], float("-inf"))
        pooled = pair_feat.amax(dim=2)
        pooled = torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))

        summary = torch.cat([encoding, pooled, static], dim=-1)[:, 1:].reshape(b * m, -1)
        hidden = self.init_hidden(summary)
        context = self.context(summary)
        scale = self.normalizer.vel_std * self.dt / self.normalizer.pos_std
        cv_step = velocity[:, 1:].reshape(b * m, 2) * scale
        previous, steps = cv_step, []
        for _ in range(self.fut_len):
            hidden = self.decoder(torch.cat([previous, context], dim=-1), hidden)
            step = cv_step + self.head(hidden)
            steps.append(step)
            previous = step
        displacement = torch.cumsum(torch.stack(steps, dim=1), dim=1)
        forecast = (position[:, 1:].reshape(b * m, 1, 2) + displacement) * self.normalizer.pos_std
        return forecast.view(b, m, self.fut_len, 2)

    def loss(self, batch: dict[str, torch.Tensor], forecast: torch.Tensor | None = None) -> torch.Tensor:
        forecast = self(batch) if forecast is None else forecast
        mask = (batch["nbr_fut_mask"] & batch["nbr_valid"][:, :, None]).to(forecast.dtype)
        error = ((forecast - batch["nbr_fut"]) / self.normalizer.pos_std).pow(2).sum(-1)
        return (error * mask).sum() / mask.sum().clamp_min(1.0)
