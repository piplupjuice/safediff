from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.1


@dataclass
class Route:
    points: np.ndarray
    arc: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        segment = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(segment)])
        dense = np.arange(0.0, arc[-1], 0.25)
        self.points = np.stack([np.interp(dense, arc, self.points[:, 0]),
                                np.interp(dense, arc, self.points[:, 1])], axis=1)
        self.arc = dense

    @property
    def length(self) -> float:
        return float(self.arc[-1])

    def pose(self, s: float) -> tuple[np.ndarray, float]:
        i = int(np.clip(np.searchsorted(self.arc, s), 1, len(self.arc) - 1))
        w = (s - self.arc[i - 1]) / max(self.arc[i] - self.arc[i - 1], 1e-9)
        position = (1 - w) * self.points[i - 1] + w * self.points[i]
        direction = self.points[i] - self.points[i - 1]
        return position, float(np.arctan2(direction[1], direction[0]))


def _unit(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), np.sin(angle)])


def _arc(center: np.ndarray, radius: float, start: float, end: float, n: int = 60) -> np.ndarray:
    angles = np.linspace(start, end, n)
    return center + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def roundabout_routes(center=(1000.0, 1000.0), radius=22.0, arm=70.0) -> list[Route]:
    c = np.asarray(center)
    routes = []
    arms = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    for a_in in arms:
        for turn in (1, 2, 3):
            entry, exit_ = a_in - 0.18, a_in + turn * np.pi / 2 + 0.18
            approach = np.stack([c + (radius + arm) * _unit(entry), c + radius * _unit(entry)])
            ring = _arc(c, radius, entry, exit_)
            leave = np.stack([c + radius * _unit(exit_), c + (radius + arm) * _unit(exit_)])
            routes.append(Route(np.concatenate([approach, ring[1:-1], leave])))
    return routes


def merging_routes(origin=(880.0, 1000.0), length=240.0) -> list[Route]:
    x0, y0 = origin
    main_right = Route(np.array([[x0, y0], [x0 + length, y0]]))
    main_left = Route(np.array([[x0, y0 + 3.6], [x0 + length, y0 + 3.6]]))
    s = np.linspace(0, 1, 40)
    curve = np.stack([x0 + 90 + 60 * s, y0 - 14 + 14 * (3 * s ** 2 - 2 * s ** 3)], axis=1)
    ramp = Route(np.concatenate([[[x0, y0 - 14]], curve, [[x0 + length, y0]]]))
    return [main_right, main_left, ramp]


def _line_intersection(p: np.ndarray, d1: np.ndarray, q: np.ndarray, d2: np.ndarray) -> np.ndarray:
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-9:
        return (p + q) / 2
    t = ((q - p)[0] * d2[1] - (q - p)[1] * d2[0]) / cross
    return p + t * d1


def intersection_routes(center=(1000.0, 1000.0), arm=70.0, lane=1.8) -> list[Route]:
    c = np.asarray(center)
    routes = []
    s = np.linspace(0, 1, 30)[:, None]
    for k in range(4):
        heading = k * np.pi / 2
        right = _unit(heading - np.pi / 2)
        start = c - arm * _unit(heading) + lane * right
        entry = c - 8.0 * _unit(heading) + lane * right
        for turn in (0, 1, -1):
            out_heading = heading + turn * np.pi / 2
            out_right = _unit(out_heading - np.pi / 2)
            exit_point = c + 8.0 * _unit(out_heading) + lane * out_right
            end = c + arm * _unit(out_heading) + lane * out_right
            control = _line_intersection(entry, _unit(heading), exit_point, _unit(out_heading))
            middle = (1 - s) ** 2 * entry + 2 * (1 - s) * s * control + s ** 2 * exit_point
            routes.append(Route(np.concatenate([[start], middle, [end]])))
    return routes


ROUTE_BUILDERS = {"Roundabout": roundabout_routes, "Merging": merging_routes, "Intersection": intersection_routes}


@dataclass
class Vehicle:
    track_id: int
    route: Route
    agent_type: str
    length: float
    width: float
    desired_speed: float
    s: float = 0.0
    speed: float = 0.0
    rows: list = field(default_factory=list)


def _leader_gap(i: int, vehicles: list[Vehicle], poses: list[tuple[np.ndarray, float]]) -> tuple[float, float]:
    position, heading = poses[i]
    forward = _unit(heading)
    best_gap, best_speed = np.inf, 0.0
    for j, (other_pos, _) in enumerate(poses):
        if j == i:
            continue
        offset = other_pos - position
        longitudinal = float(offset @ forward)
        lateral = abs(float(offset[0] * forward[1] - offset[1] * forward[0]))
        if 0.0 < longitudinal < 45.0 and lateral < 2.2:
            gap = longitudinal - 0.5 * (vehicles[i].length + vehicles[j].length)
            if gap < best_gap:
                best_gap, best_speed = gap, vehicles[j].speed
    return best_gap, best_speed


def simulate_recording(location_kind: str, duration_s: float, rng: np.random.Generator) -> pd.DataFrame:
    routes = ROUTE_BUILDERS[location_kind]()
    speed_range = {"Roundabout": (6.0, 9.0), "Merging": (10.0, 16.0), "Intersection": (7.0, 11.0)}[location_kind]
    arrivals_per_route_per_s = {"Roundabout": 0.04, "Merging": 0.2, "Intersection": 0.035}[location_kind]
    active: list[Vehicle] = []
    finished: list[Vehicle] = []
    next_id = 1
    for frame in range(int(duration_s / DT)):
        for route in routes:
            entry_clear = all(np.linalg.norm(v.route.pose(v.s)[0] - route.points[0]) > 12.0 for v in active)
            if rng.random() < arrivals_per_route_per_s * DT and entry_clear:
                truck = rng.random() < 0.1
                desired = rng.uniform(*speed_range)
                active.append(Vehicle(next_id, route, "truck" if truck else "car",
                                      rng.uniform(7.0, 9.0) if truck else rng.uniform(4.2, 5.0),
                                      2.5 if truck else rng.uniform(1.7, 2.0), desired, 0.0, desired * 0.8))
                next_id += 1
        poses = [v.route.pose(v.s) for v in active]
        for i, vehicle in enumerate(active):
            gap, leader_speed = _leader_gap(i, active, poses)
            v, v0 = vehicle.speed, vehicle.desired_speed
            s_star = 2.0 + v * 1.2 + v * (v - leader_speed) / (2 * np.sqrt(1.5 * 2.0))
            accel = 1.5 * (1 - (v / v0) ** 4 - (max(s_star, 0.0) / max(gap, 0.5)) ** 2 if np.isfinite(gap)
                           else 1 - (v / v0) ** 4)
            vehicle.speed = float(np.clip(v + np.clip(accel, -6.0, 2.0) * DT, 0.0, None))
            vehicle.s += vehicle.speed * DT
        still_active = []
        for vehicle in active:
            if vehicle.s >= vehicle.route.length - 0.5:
                finished.append(vehicle)
                continue
            position, heading = vehicle.route.pose(vehicle.s)
            vehicle.rows.append((vehicle.track_id, frame, frame * 100, vehicle.agent_type, position[0], position[1],
                                 vehicle.speed * np.cos(heading), vehicle.speed * np.sin(heading), heading,
                                 vehicle.length, vehicle.width))
            still_active.append(vehicle)
        active = still_active
    rows = [row for vehicle in finished + active for row in vehicle.rows]
    columns = ["track_id", "frame_id", "timestamp_ms", "agent_type", "x", "y", "vx", "vy", "psi_rad",
               "length", "width"]
    return pd.DataFrame(rows, columns=columns).round(3)


def write_osm_xy(routes: list[Route], path: Path) -> None:
    lines = ["<osm_xy>"]
    node_id, ways = 1000, []
    for route in routes:
        refs = []
        for x, y in route.points[::8]:
            lines.append(f'  <node id="{node_id}" x="{x:.3f}" y="{y:.3f}" />')
            refs.append(node_id)
            node_id += 1
        ways.append(refs)
    for way_id, refs in enumerate(ways, start=10000):
        lines.append(f'  <way id="{way_id}">')
        lines.extend(f'    <nd ref="{ref}" />' for ref in refs)
        lines.append('    <tag k="type" v="line_thin" />')
        lines.append('    <tag k="subtype" v="dashed" />')
        lines.append("  </way>")
    lines.append("</osm_xy>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_synthetic_dataset(raw_dir: Path, locations: list[str], recordings_per_location: int,
                               duration_s: float, seed: int) -> list[Path]:
    rng = np.random.default_rng(seed)
    created = []
    for location in locations:
        kind = next(k for k in ROUTE_BUILDERS if k in location)
        write_osm_xy(ROUTE_BUILDERS[kind](), raw_dir / "maps" / f"{location}.osm_xy")
        for index in range(recordings_per_location):
            path = raw_dir / "recorded_trackfiles" / location / f"vehicle_tracks_{index:03d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            simulate_recording(kind, duration_s, rng).to_csv(path, index=False)
            created.append(path)
    return created
