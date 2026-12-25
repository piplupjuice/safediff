from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .common import FEATURES_PER_STEP, STATIC_FEATURES, Normalizer


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=timestep.device) * -scale)
        args = timestep.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                                   nn.GroupNorm(n_groups, out_ch), nn.Mish())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.block1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.block2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out_ch))
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        out = self.block2(scale * out + bias)
        return out + self.residual(x)


class Downsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, length: int) -> torch.Tensor:
        return self.conv(x, output_size=[length])


class ConditionalUnet1D(nn.Module):
    def __init__(self, input_dim: int, global_cond_dim: int, down_dims: Sequence[int], kernel_size: int,
                 n_groups: int, step_embed_dim: int):
        super().__init__()
        self.step_encoder = nn.Sequential(SinusoidalPosEmb(step_embed_dim),
                                          nn.Linear(step_embed_dim, step_embed_dim * 4), nn.Mish(),
                                          nn.Linear(step_embed_dim * 4, step_embed_dim))
        cond_dim = step_embed_dim + global_cond_dim
        dims = [input_dim, *down_dims]
        pairs = list(zip(dims[:-1], dims[1:]))
        self.downs = nn.ModuleList()
        for i, (dim_in, dim_out) in enumerate(pairs):
            last = i == len(pairs) - 1
            self.downs.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size, n_groups),
                Downsample1d(dim_out) if not last else nn.Identity()]))
        mid = down_dims[-1]
        self.mids = nn.ModuleList([ConditionalResidualBlock1D(mid, mid, cond_dim, kernel_size, n_groups),
                                   ConditionalResidualBlock1D(mid, mid, cond_dim, kernel_size, n_groups)])
        self.ups = nn.ModuleList()
        for dim_in, dim_out in reversed(pairs[1:]):
            self.ups.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, kernel_size, n_groups),
                Upsample1d(dim_in)]))
        self.final = nn.Sequential(Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
                                   nn.Conv1d(down_dims[0], input_dim, 1))

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        x = sample.transpose(1, 2)
        cond = torch.cat([self.step_encoder(timestep), global_cond], dim=-1)
        skips = []
        for res1, res2, down in self.downs:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = down(x)
        for block in self.mids:
            x = block(x, cond)
        for res1, res2, up in self.ups:
            x = torch.cat([x, skips.pop()], dim=1)
            x = res2(res1(x, cond), cond)
            x = up(x, skips[-1].shape[-1])
        return self.final(x).transpose(1, 2)


class SceneEncoder(nn.Module):
    def __init__(self, hist_len: int, dim: int, layers: int, heads: int, dropout: float, out_dim: int):
        super().__init__()
        self.agent_mlp = nn.Sequential(nn.Linear(hist_len * FEATURES_PER_STEP + STATIC_FEATURES, dim), nn.Mish(),
                                       nn.Linear(dim, dim))
        self.role = nn.Embedding(2, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, out_dim))

    def forward(self, features: torch.Tensor, agent_mask: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        batch, agents = agent_mask.shape
        tokens = self.agent_mlp(torch.cat([features.flatten(2), static], dim=-1))
        role = torch.ones(batch, agents, dtype=torch.long, device=features.device)
        role[:, 0] = 0
        tokens = self.transformer(tokens + self.role(role), src_key_padding_mask=~agent_mask)
        return self.out(tokens[:, 0])


def cosine_betas(num_steps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    return (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=max_beta).float()


class DDPMScheduler(nn.Module):
    def __init__(self, num_steps: int, schedule: str = "cosine"):
        super().__init__()
        if schedule == "cosine":
            betas = cosine_betas(num_steps)
        elif schedule == "linear":
            betas = torch.linspace(1e-4, 2e-2, num_steps)
        else:
            raise ValueError(f"Unknown beta schedule '{schedule}'")
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])
        self.num_steps = num_steps
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", alpha_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1 - alpha_bar).sqrt())
        self.register_buffer("posterior_std", (betas * (1 - alpha_bar_prev) / (1 - alpha_bar)).clamp_min(1e-20).sqrt())
        self.register_buffer("coef_x0", betas * alpha_bar_prev.sqrt() / (1 - alpha_bar))
        self.register_buffer("coef_xt", (1 - alpha_bar_prev) * alphas.sqrt() / (1 - alpha_bar))

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shape = (-1,) + (1,) * (x0.dim() - 1)
        return self.sqrt_alpha_bar[t].view(shape) * x0 + self.sqrt_one_minus_alpha_bar[t].view(shape) * noise

    def step(self, eps: torch.Tensor, t: int, x_t: torch.Tensor, clip: float | None,
             generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = (x_t - self.sqrt_one_minus_alpha_bar[t] * eps) / self.sqrt_alpha_bar[t]
        if clip is not None:
            x0 = x0.clamp(-clip, clip)
        mean = self.coef_x0[t] * x0 + self.coef_xt[t] * x_t
        if t > 0:
            noise = torch.randn(x_t.shape, generator=generator, device=x_t.device, dtype=x_t.dtype)
            mean = mean + self.posterior_std[t] * noise
        return mean, x0


class TrajectoryDiffusion(nn.Module):
    def __init__(self, model_cfg: dict, hist_len: int, fut_len: int, pos_std: float, vel_std: float):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.fut_len = fut_len
        self.clip_sample = model_cfg.get("clip_sample")
        self.normalizer = Normalizer(pos_std, vel_std)
        self.encoder = SceneEncoder(hist_len, model_cfg["encoder_dim"], model_cfg["encoder_layers"],
                                    model_cfg["encoder_heads"], model_cfg["dropout"], model_cfg["cond_dim"])
        self.unet = ConditionalUnet1D(2, model_cfg["cond_dim"], model_cfg["down_dims"], model_cfg["kernel_size"],
                                      model_cfg["n_groups"], model_cfg["step_embed_dim"])
        self.scheduler = DDPMScheduler(model_cfg["num_diffusion_steps"], model_cfg["beta_schedule"])

    def condition(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(*self.normalizer.agent_features(batch))

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x0 = batch["ego_fut"] / self.normalizer.pos_std
        t = torch.randint(0, self.scheduler.num_steps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        prediction = self.unet(self.scheduler.add_noise(x0, noise, t), t, self.condition(batch))
        return F.mse_loss(prediction, noise)

    @torch.no_grad()
    def sample(self, batch: dict[str, torch.Tensor], num_samples: int, generator: torch.Generator | None = None,
               keep_steps: Sequence[int] = ()) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        cond = self.condition(batch).repeat_interleave(num_samples, dim=0)
        batch_size = batch["ego_fut"].shape[0]
        shape = (batch_size * num_samples, self.fut_len, 2)
        x = torch.randn(shape, generator=generator, device=cond.device, dtype=cond.dtype)
        kept: dict[int, torch.Tensor] = {}
        if self.scheduler.num_steps in keep_steps:
            kept[self.scheduler.num_steps] = x.clone()
        for t in reversed(range(self.scheduler.num_steps)):
            timestep = torch.full((shape[0],), t, device=cond.device, dtype=torch.long)
            eps = self.unet(x, timestep, cond)
            x, _ = self.scheduler.step(eps, t, x, self.clip_sample, generator)
            if t in keep_steps:
                kept[t] = x.clone()
        scale = self.normalizer.pos_std
        reshape = lambda value: (value * scale).view(batch_size, num_samples, self.fut_len, 2)
        return reshape(x), {step: reshape(value) for step, value in kept.items()}
