from __future__ import annotations

import numpy as np
import torch


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def rotate_np(xy: np.ndarray, angle: np.ndarray) -> np.ndarray:
    cos, sin = np.cos(angle), np.sin(angle)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([cos * x - sin * y, sin * x + cos * y], axis=-1)


def _per_window(values: np.ndarray, extra_axes: int, trailing: tuple[int, ...] = ()) -> np.ndarray:
    return values.reshape((values.shape[0],) + (1,) * extra_axes + trailing)


def to_ego_frame(points: np.ndarray, origin: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    extra = points.ndim - 2
    return rotate_np(points - _per_window(origin, extra, (2,)), -_per_window(yaw, extra))


def from_ego_frame(points: np.ndarray, origin: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    extra = points.ndim - 2
    return rotate_np(points, _per_window(yaw, extra)) + _per_window(origin, extra, (2,))


def rotate_vectors_to_ego(vectors: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    return rotate_np(vectors, -_per_window(yaw, vectors.ndim - 2))


def box_corners(center: torch.Tensor, yaw: torch.Tensor, length: torch.Tensor,
                width: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    half_l, half_w = length / 2.0, width / 2.0
    signs = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]],
                         device=center.device, dtype=center.dtype)
    local_x = signs[:, 0] * half_l.unsqueeze(-1)
    local_y = signs[:, 1] * half_w.unsqueeze(-1)
    world_x = center[..., 0:1] + cos.unsqueeze(-1) * local_x - sin.unsqueeze(-1) * local_y
    world_y = center[..., 1:2] + sin.unsqueeze(-1) * local_x + cos.unsqueeze(-1) * local_y
    return torch.stack([world_x, world_y], dim=-1)


def _points_to_segments(points: torch.Tensor, seg_start: torch.Tensor,
                        seg_end: torch.Tensor) -> torch.Tensor:
    direction = seg_end - seg_start
    offset = points.unsqueeze(-2) - seg_start.unsqueeze(-3)
    length_sq = (direction * direction).sum(-1).clamp_min(1e-12)
    t = ((offset * direction.unsqueeze(-3)).sum(-1) / length_sq.unsqueeze(-2)).clamp(0.0, 1.0)
    closest = seg_start.unsqueeze(-3) + t.unsqueeze(-1) * direction.unsqueeze(-3)
    return torch.linalg.norm(points.unsqueeze(-2) - closest, dim=-1)


def polygon_distance(poly_a: torch.Tensor, poly_b: torch.Tensor) -> torch.Tensor:
    a_next = torch.roll(poly_a, shifts=-1, dims=-2)
    b_next = torch.roll(poly_b, shifts=-1, dims=-2)
    a_to_b = _points_to_segments(poly_a, poly_b, b_next).amin(dim=(-1, -2))
    b_to_a = _points_to_segments(poly_b, poly_a, a_next).amin(dim=(-1, -2))
    return torch.minimum(a_to_b, b_to_a)


def rectangles_overlap(rect_a: torch.Tensor, rect_b: torch.Tensor) -> torch.Tensor:
    rect_a, rect_b = torch.broadcast_tensors(rect_a, rect_b)
    axes = torch.stack([rect_a[..., 1, :] - rect_a[..., 0, :], rect_a[..., 2, :] - rect_a[..., 1, :],
                        rect_b[..., 1, :] - rect_b[..., 0, :], rect_b[..., 2, :] - rect_b[..., 1, :]],
                       dim=-2)
    proj_a = torch.einsum("...ac,...vc->...av", axes, rect_a)
    proj_b = torch.einsum("...ac,...vc->...av", axes, rect_b)
    separated = (proj_a.amax(-1) < proj_b.amin(-1)) | (proj_b.amax(-1) < proj_a.amin(-1))
    return ~separated.any(dim=-1)


def box_clearance(rect_a: torch.Tensor, rect_b: torch.Tensor) -> torch.Tensor:
    distance = polygon_distance(rect_a, rect_b)
    return torch.where(rectangles_overlap(rect_a, rect_b), torch.zeros_like(distance), distance)


def heading_from_path(path: torch.Tensor, start: torch.Tensor, init_yaw: torch.Tensor,
                      min_step: float) -> torch.Tensor:
    previous = torch.cat([start.unsqueeze(-2), path[..., :-1, :]], dim=-2)
    step = path - previous
    raw = torch.atan2(step[..., 1], step[..., 0])
    moving = torch.linalg.norm(step, dim=-1) > min_step
    headings = []
    current = init_yaw
    for k in range(path.shape[-2]):
        current = torch.where(moving[..., k], raw[..., k], current)
        headings.append(current)
    return torch.stack(headings, dim=-1)


def pairwise_clearance(ego_path: torch.Tensor, ego_yaw: torch.Tensor, ego_size: torch.Tensor,
                       other_path: torch.Tensor, other_yaw: torch.Tensor, other_size: torch.Tensor,
                       other_mask: torch.Tensor) -> torch.Tensor:
    ego_boxes = box_corners(ego_path, ego_yaw, ego_size[:, None, None, 0], ego_size[:, None, None, 1])
    other_boxes = box_corners(other_path, other_yaw, other_size[..., 0:1].expand_as(other_yaw),
                              other_size[..., 1:2].expand_as(other_yaw))
    clearance = box_clearance(ego_boxes[:, :, None], other_boxes[:, None])
    return clearance.masked_fill(~other_mask[:, None], float("inf"))


def center_distance(ego_path: torch.Tensor, other_path: torch.Tensor,
                    other_mask: torch.Tensor) -> torch.Tensor:
    distance = torch.linalg.norm(ego_path[:, :, None] - other_path[:, None], dim=-1)
    return distance.masked_fill(~other_mask[:, None], float("inf"))
