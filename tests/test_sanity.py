from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.dataset import WindowTensors, load_split
from src.geometry import (box_clearance, box_corners, from_ego_frame, heading_from_path, rotate_np,
                          to_ego_frame)
from src.inference import build_diffusion, build_gru
from src.metrics import diversity, min_of_k_errors, spearman_per_scene
from src.models.constant_velocity import constant_velocity, neighbour_cv_forecast
from src.models.diffusion_unet import ConditionalUnet1D, DDPMScheduler
from src.preprocessing import SPLITS, prepare_dataset, split_recordings, discover_recordings
from src.selection import (forward_progress, mean_squared_jerk, risk_from_clearance, select_geometric,
                           select_medoid)
from src.synthetic import generate_synthetic_dataset
from src.utils import save_json


@pytest.fixture(scope="session")
def cfg():
    return load_config(overrides=["data.max_windows_per_location=400", "diffusion.num_diffusion_steps=10",
                                  "diffusion.down_dims=[16, 32, 64]", "diffusion.encoder_dim=32",
                                  "diffusion.cond_dim=32", "gru.hidden_dim=32", "gru.interaction_dim=32"])


@pytest.fixture(scope="session")
def dataset(tmp_path_factory, cfg):
    root = tmp_path_factory.mktemp("synthetic")
    raw, processed = root / "raw", root / "processed"
    generate_synthetic_dataset(raw, ["SYN_Roundabout", "SYN_Merging", "SYN_Intersection"], 3, 40.0, seed=1)
    result = prepare_dataset(cfg, raw, processed, log=lambda _: None)
    save_json(result["stats"], processed / "stats.json")
    return {"raw": raw, "processed": processed, "result": result,
            "splits": {s: load_split(processed, s) for s in SPLITS}}


def test_ego_frame_round_trip_and_distance_preservation():
    rng = np.random.default_rng(0)
    points = rng.normal(1000, 30, size=(5, 3, 7, 2))
    origin, yaw = rng.normal(1000, 30, size=(5, 2)), rng.uniform(-np.pi, np.pi, 5)
    local = to_ego_frame(points, origin, yaw)
    np.testing.assert_allclose(from_ego_frame(local, origin, yaw), points, atol=1e-9)
    d_world = np.linalg.norm(points[:, 0, 0] - points[:, 1, 3], axis=-1)
    d_local = np.linalg.norm(local[:, 0, 0] - local[:, 1, 3], axis=-1)
    np.testing.assert_allclose(d_world, d_local, atol=1e-9)


def test_heading_becomes_plus_x():
    origin, yaw = np.array([[10.0, 5.0]]), np.array([0.7])
    ahead = origin + 3.0 * np.array([[math.cos(0.7), math.sin(0.7)]])
    np.testing.assert_allclose(to_ego_frame(ahead[:, None], origin, yaw)[0, 0], [3.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rotate_np(np.array([1.0, 0.0]), np.pi / 2), [0.0, 1.0], atol=1e-12)


def _box(x, y, yaw=0.0, length=4.0, width=2.0):
    t = torch.tensor
    return box_corners(t([x, y]), t(yaw), t(length), t(width))


def test_box_clearance_known_cases():
    assert box_clearance(_box(0, 0), _box(10, 0)).item() == pytest.approx(6.0)
    assert box_clearance(_box(0, 0), _box(0, 5)).item() == pytest.approx(3.0)
    assert box_clearance(_box(0, 0), _box(3, 0)).item() == 0.0
    assert box_clearance(_box(0, 0), _box(10, 0, yaw=math.pi / 2)).item() == pytest.approx(7.0)
    diagonal = box_clearance(_box(0, 0), _box(6, 4)).item()
    assert diagonal == pytest.approx(math.hypot(2.0, 2.0), rel=1e-5)


def test_heading_holds_when_stopped():
    path = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
    yaw = heading_from_path(path, torch.zeros(1, 2), torch.zeros(1), min_step=0.05)
    np.testing.assert_allclose(yaw[0].numpy(), [0.0, 0.0, math.pi / 2], atol=1e-6)


def test_split_is_by_recording_and_stratified(dataset):
    recordings = discover_recordings(dataset["raw"])
    assignment = split_recordings(recordings, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    for location in {r.location for r in recordings}:
        splits = {assignment[r.recording_id] for r in recordings if r.location == location}
        assert splits == {"train", "val", "test"}
    used = {s: set(np.unique(d.arrays["recording_idx"])) for s, d in dataset["splits"].items()}
    assert not (used["train"] & used["val"]) and not (used["train"] & used["test"]) and not (used["val"] & used["test"])


def test_window_shapes_and_ego_frame(dataset, cfg):
    data = dataset["splits"]["train"].arrays
    n, h, t, m = len(data["ego_fut"]), cfg.data.hist_len, cfg.data.fut_len, cfg.data.max_neighbors
    assert data["ego_hist"].shape == (n, h, 4) and data["ego_fut"].shape == (n, t, 2)
    assert data["nbr_hist"].shape == (n, m, h, 4) and data["nbr_fut_mask"].shape == (n, m, t)
    np.testing.assert_allclose(data["ego_hist"][:, -1, :2], 0.0, atol=1e-4)
    moving = np.linalg.norm(data["ego_hist"][:, -1, 2:], axis=1) > 1.0
    assert np.all(np.abs(data["ego_hist"][moving, -1, 3]) < 0.05 * np.abs(data["ego_hist"][moving, -1, 2]) + 1e-3)


def test_masks_padding_and_radius(dataset, cfg):
    data = dataset["splits"]["train"].arrays
    assert np.all(data["nbr_hist"][~data["nbr_hist_mask"]] == 0)
    assert np.all(data["nbr_fut"][~data["nbr_fut_mask"]] == 0)
    distance = np.linalg.norm(data["nbr_hist"][:, :, -1, :2], axis=-1)
    assert np.all(distance[data["nbr_valid"]] <= cfg.data.neighbor_radius_m + 1e-3)
    for d, v in zip(distance, data["nbr_valid"]):
        assert np.all(np.diff(d[v]) >= -1e-4)


def test_velocity_matches_positions(dataset, cfg):
    data = dataset["splits"]["train"].arrays
    finite = np.diff(data["ego_hist"][:, :, :2], axis=1) / cfg.data.dt
    mean_v = 0.5 * (data["ego_hist"][:, 1:, 2:] + data["ego_hist"][:, :-1, 2:])
    assert np.median(np.linalg.norm(finite - mean_v, axis=-1)) < 0.1


def test_stats_come_from_train_only(dataset):
    stats = dataset["result"]["stats"]
    assert stats["num_train_windows"] == len(dataset["splits"]["train"])
    assert stats["pos_std"] > 0 and stats["vel_std"] > 0


def test_unet_preserves_shape():
    net = ConditionalUnet1D(2, 16, [16, 32, 64], 5, 8, 16)
    out = net(torch.randn(3, 30, 2), torch.tensor([0, 5, 9]), torch.randn(3, 16))
    assert out.shape == (3, 30, 2)


def test_ddpm_schedule_and_noise():
    scheduler = DDPMScheduler(50)
    assert torch.all(scheduler.alpha_bar[1:] < scheduler.alpha_bar[:-1])
    assert 0 < scheduler.alpha_bar[-1] < 0.01 and scheduler.alpha_bar[0] > 0.99
    x0 = torch.randn(4, 30, 2)
    noisy = scheduler.add_noise(x0, torch.zeros_like(x0), torch.zeros(4, dtype=torch.long))
    assert torch.allclose(noisy, x0 * scheduler.sqrt_alpha_bar[0])


def test_diffusion_loss_and_sampling(dataset, cfg):
    stats = dataset["result"]["stats"]
    model = build_diffusion(cfg, stats)
    batch = WindowTensors(dataset["splits"]["val"], torch.device("cpu")).batch(slice(0, 6))
    assert torch.isfinite(model.loss(batch))
    model.eval()
    generator = torch.Generator().manual_seed(0)
    candidates, kept = model.sample(batch, 4, generator, keep_steps=[10, 0])
    assert candidates.shape == (6, 4, cfg.data.fut_len, 2) and set(kept) == {10, 0}
    again, _ = model.sample(batch, 4, torch.Generator().manual_seed(0))
    assert torch.equal(candidates, again)


def test_gru_starts_as_constant_velocity_and_masks_padding(dataset, cfg):
    stats = dataset["result"]["stats"]
    model = build_gru(cfg, stats).eval()
    batch = WindowTensors(dataset["splits"]["val"], torch.device("cpu")).batch(slice(0, 8))
    forecast = model(batch)
    cv = neighbour_cv_forecast(batch, cfg.data.fut_len, cfg.data.dt)
    valid = batch["nbr_valid"]
    assert torch.allclose(forecast[valid], cv[valid], atol=1e-3)
    loss = model.loss(batch, forecast)
    corrupted = {**batch, "nbr_fut": batch["nbr_fut"].masked_fill(~batch["nbr_fut_mask"][..., None], 1e6)}
    assert torch.allclose(loss, model.loss(corrupted, forecast))


def test_constant_velocity_is_exact():
    out = constant_velocity(torch.tensor([1.0, 2.0]), torch.tensor([10.0, 0.0]), 3, 0.1)
    np.testing.assert_allclose(out.numpy(), [[2, 2], [3, 2], [4, 2]], atol=1e-6)


def test_jerk_zero_for_constant_velocity_and_progress():
    t = torch.arange(1, 31, dtype=torch.float32)[:, None] * 0.1
    path = torch.cat([t * 10.0, torch.zeros_like(t)], dim=-1)[None]
    history = torch.cat([torch.arange(-19, 1, dtype=torch.float32)[:, None] * 1.0, torch.zeros(20, 1)], dim=-1)[None]
    assert mean_squared_jerk(path, history, 0.1).item() == pytest.approx(0.0, abs=1e-3)
    assert forward_progress(path).item() == pytest.approx(30.0, rel=1e-5)


def test_medoid_picks_the_central_candidate():
    offsets = torch.tensor([0.0, 1.0, -1.0, 5.0])
    candidates = torch.zeros(1, 4, 30, 2)
    candidates[0, :, :, 1] = offsets[:, None]
    assert select_medoid(candidates).item() == 0


def test_risk_penalty_shape():
    clearance = torch.tensor([[[5.0, 5.0], [0.5, 5.0], [0.0, 5.0]]])
    risk = risk_from_clearance(clearance, margin=1.0, overlap_penalty=10.0)[0]
    assert risk[0] == 0 and 0 < risk[1] < 1 and risk[2] > 10


def test_geometric_filter_prefers_progress_among_safe():
    clearance = torch.tensor([[3.0, 0.2, 3.0]])
    ttc = torch.tensor([[5.0, 5.0, 5.0]])
    progress = torch.tensor([[10.0, 30.0, 20.0]])
    assert select_geometric(clearance, ttc, progress, 1.0, 2.0).item() == 2
    none_safe = select_geometric(torch.tensor([[0.1, 0.5]]), torch.tensor([[5.0, 5.0]]), torch.tensor([[1.0, 0.0]]), 1.0, 2.0)
    assert none_safe.item() == 1


def test_min_of_k_and_diversity():
    target = torch.zeros(1, 30, 2)
    candidates = torch.stack([torch.full((30, 2), 1.0), torch.zeros(30, 2)])[None]
    errors = min_of_k_errors(candidates, target)
    assert errors["min_ade"].item() == 0.0 and errors["mean_ade"].item() == pytest.approx(math.sqrt(2) / 2)
    assert diversity(candidates).item() == pytest.approx(math.sqrt(2))


def test_spearman_handles_ties_and_constants():
    rho = spearman_per_scene(np.array([[1, 2, 3], [1, 1, 1]], float), np.array([[3, 2, 1], [1, 2, 3]], float))
    assert rho[0] == pytest.approx(-1.0) and np.isnan(rho[1])
