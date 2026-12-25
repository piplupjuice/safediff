from __future__ import annotations

import numpy as np
import pytest
import torch

from src.conformal import conformal_quantile, empirical_coverage, fit_conformal
from src.models.diffusion_unet import TrajectoryDiffusion
from src.reactive import IDMParams, forward_fill_path, simulate_reactive
from src.sampling import (HISTORY_PAD, RiskGuidance, circle_cover, ddim_sample, ddim_timesteps, smooth_paths,
                          smoothing_matrix, temporal_gaussian)

T, H, DT = 30, 20, 0.1


def tiny_diffusion(steps: int = 20) -> TrajectoryDiffusion:
    cfg = {"encoder_dim": 16, "encoder_layers": 1, "encoder_heads": 2, "dropout": 0.0, "cond_dim": 16,
           "down_dims": [8, 16], "kernel_size": 3, "n_groups": 4, "step_embed_dim": 8,
           "num_diffusion_steps": steps, "beta_schedule": "cosine", "clip_sample": 6.0}
    return TrajectoryDiffusion(cfg, H, T, pos_std=10.0, vel_std=3.0).eval()


def scene_batch(b: int = 2, m: int = 3) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {"ego_hist": torch.randn(b, H, 4, generator=g), "ego_fut": torch.randn(b, T, 2, generator=g),
            "ego_size": torch.tensor([[4.5, 2.0]]).repeat(b, 1),
            "nbr_hist": torch.randn(b, m, H, 4, generator=g), "nbr_hist_mask": torch.ones(b, m, H, dtype=torch.bool),
            "nbr_fut": torch.randn(b, m, T, 2, generator=g), "nbr_fut_mask": torch.ones(b, m, T, dtype=torch.bool),
            "nbr_yaw": torch.zeros(b, m, H + T), "nbr_size": torch.tensor([4.5, 2.0]).repeat(b, m, 1),
            "nbr_valid": torch.ones(b, m, dtype=torch.bool)}


@pytest.mark.parametrize("power", [1.0, 0.5])
@pytest.mark.parametrize("steps", [1, 5, 10, 20])
def test_ddim_timesteps_descending_distinct(steps, power):
    ts = ddim_timesteps(100, steps, power)
    assert len(ts) == steps and ts[-1] == 0 and len(set(ts)) == steps
    assert all(a > b for a, b in zip(ts, ts[1:]))
    if steps > 1:
        assert ts[0] == 99


def test_ddim_deterministic_given_noise_and_shape():
    model = tiny_diffusion()
    batch = scene_batch()
    noise = torch.randn(2, 4, T, 2, generator=torch.Generator().manual_seed(1))
    a = ddim_sample(model, batch, 4, 5, noise=noise, spacing_power=0.5)
    b = ddim_sample(model, batch, 4, 5, noise=noise, spacing_power=0.5)
    assert a.shape == (2, 4, T, 2) and torch.isfinite(a).all()
    assert torch.equal(a, b)


def test_ddim_prefix_noise_gives_prefix_candidates():
    model = tiny_diffusion()
    batch = scene_batch()
    noise = torch.randn(2, 8, T, 2, generator=torch.Generator().manual_seed(2))
    full = ddim_sample(model, batch, 8, 5, noise=noise)
    part = ddim_sample(model, batch, 4, 5, noise=noise[:, :4].contiguous())
    assert torch.allclose(full[:, :4], part, atol=1e-5)


def test_smoothing_identity_and_polynomial_preservation():
    hist = torch.randn(3, H, 2)
    paths = torch.randn(3, 2, T, 2)
    assert torch.allclose(smooth_paths(paths, hist, smoothing_matrix(T, 0)), paths, atol=1e-6)
    t = torch.arange(-HISTORY_PAD + 1, T + 1, dtype=torch.float32) * DT
    cubic = torch.stack([1 + 2 * t - 0.5 * t ** 2 + 0.1 * t ** 3, 0.3 * t ** 2], dim=-1)
    hist_c = torch.zeros(1, H, 2)
    hist_c[:, -HISTORY_PAD:] = cubic[:HISTORY_PAD]
    fut_c = cubic[HISTORY_PAD:][None, None]
    for window in (5, 11, 21):
        out = smooth_paths(fut_c, hist_c, smoothing_matrix(T, window, 3))
        assert torch.allclose(out, fut_c, atol=1e-4), window


def test_smoothing_reduces_noise():
    t = torch.arange(1, T + 1, dtype=torch.float32) * DT
    clean = torch.stack([10 * t, torch.zeros_like(t)], dim=-1)[None, None]
    hist = torch.zeros(1, H, 2)
    hist[0, :, 0] = 10 * DT * torch.arange(-H + 1, 1, dtype=torch.float32)
    noisy = clean + 0.01 * torch.randn(1, 1, T, 2, generator=torch.Generator().manual_seed(3))
    out = smooth_paths(noisy, hist, smoothing_matrix(T, 11))
    assert (out - clean).abs().mean() < (noisy - clean).abs().mean()


def test_circle_cover_contains_rectangle_corners():
    centre, radius = circle_cover(torch.zeros(1, 2), torch.zeros(1), torch.tensor([4.5]), torch.tensor([2.0]))
    corners = torch.tensor([[2.25, 1.0], [-2.25, 1.0], [2.25, -1.0], [-2.25, -1.0]])
    distance = torch.cdist(corners, centre[0]).amin(-1)
    assert (distance <= radius + 1e-6).all()


def test_guidance_step_increases_clearance():
    b, k = 1, 2
    ego = torch.zeros(b * k, T, 2)
    ego[..., 0] = torch.linspace(0.5, 15, T)
    obstacle = torch.zeros(b, 1, T, 2)
    obstacle[..., 0] = 8.0
    obstacle[..., 1] = 1.5
    guide = RiskGuidance(obstacle, torch.zeros(b, 1, T), torch.tensor([[[4.5, 2.0]]]),
                         torch.ones(b, 1, T, dtype=torch.bool), torch.tensor([[4.5, 2.0]]), margin=2.0, step_size=0.05)
    before = guide.penalty(ego, k)
    after = guide.penalty(guide.apply(ego, k), k)
    assert (after < before).all() and before.sum() > 0


def test_temporal_gaussian_preserves_constants():
    x = torch.full((2, T, 2), 3.0)
    assert torch.allclose(temporal_gaussian(x, 3.0), x, atol=1e-5)


def test_conformal_quantile_edge_cases():
    values = np.arange(1, 101, dtype=float)
    assert conformal_quantile(values, 1.0) == 0.0
    assert conformal_quantile(values, 0.1) == 91.0
    assert conformal_quantile(values, 0.001) == float("inf")


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    steps = np.arange(1, T + 1) * DT
    errors = np.abs(rng.normal(size=(6000, T))) * steps[None] * rng.uniform(0.5, 2.0, size=(6000, 1))
    model = fit_conformal(errors[:4000], np.arange(4000) // 10, [0.1, 0.3])
    for alpha in (0.1, 0.3):
        coverage = empirical_coverage(model, errors[4000:], alpha)
        assert abs(coverage - (1 - alpha)) < 0.04, (alpha, coverage)


def follow_scene(speed: float = 10.0, start: float = -30.0) -> dict[str, torch.Tensor]:
    batch = {"nbr_hist": torch.zeros(1, 1, H, 4), "nbr_fut": torch.zeros(1, 1, T, 2),
             "nbr_fut_mask": torch.ones(1, 1, T, dtype=torch.bool), "nbr_valid": torch.ones(1, 1, dtype=torch.bool),
             "nbr_yaw": torch.zeros(1, 1, H + T), "nbr_size": torch.tensor([[[4.5, 2.0]]]),
             "ego_size": torch.tensor([[4.5, 2.0]]), "ego_hist": torch.zeros(1, H, 4)}
    batch["nbr_hist"][0, 0, :, 0] = start - speed * DT * torch.arange(H - 1, -1, -1).float()
    batch["nbr_hist"][0, 0, :, 2] = speed
    batch["nbr_fut"][0, 0, :, 0] = start + speed * DT * torch.arange(1, T + 1).float()
    return batch


def test_reactive_replays_recording_when_ego_is_not_in_the_way():
    batch = follow_scene(start=-60.0)
    plan = torch.zeros(1, T, 2)
    plan[0, :, 0] = 15.0 * DT * torch.arange(1, T + 1)
    batch["ego_hist"][0, :, 2] = 15.0
    sim = simulate_reactive(plan, batch, DT, IDMParams())
    assert torch.allclose(sim["paths"], batch["nbr_fut"], atol=1e-3)
    assert not bool(sim["affected"][0])


def test_reactive_neighbour_stops_behind_stopped_ego():
    batch = follow_scene(speed=10.0, start=-30.0)
    assert float(batch["nbr_fut"][0, 0, -1, 0]) == pytest.approx(0.0)
    sim = simulate_reactive(torch.zeros(1, T, 2), batch, DT, IDMParams())
    final_x = float(sim["paths"][0, 0, -1, 0])
    assert final_x < -4.5 and bool(sim["affected"][0])


def test_reactive_ignores_ego_beyond_the_recorded_path():
    batch = follow_scene(speed=10.0, start=-40.0)
    sim = simulate_reactive(torch.zeros(1, T, 2), batch, DT, IDMParams())
    assert torch.allclose(sim["paths"], batch["nbr_fut"], atol=1e-3)


def test_forward_fill_path():
    fut = torch.arange(1, T + 1, dtype=torch.float32)[None, None, :, None].repeat(1, 1, 1, 2)
    mask = torch.ones(1, 1, T, dtype=torch.bool)
    mask[..., 10:] = False
    poly = forward_fill_path(fut, mask, torch.zeros(1, 1, 2))
    assert poly.shape == (1, 1, T + 1, 2)
    assert torch.all(poly[0, 0, 11:, 0] == 10.0) and poly[0, 0, 0, 0] == 0.0
