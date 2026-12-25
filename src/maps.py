from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

LINE_STYLES = {
    "curbstone": {"color": "#4a4a4a", "lw": 1.4, "ls": "-"},
    "road_border": {"color": "#4a4a4a", "lw": 1.4, "ls": "-"},
    "line_thick": {"color": "#8c8c8c", "lw": 1.2, "ls": "-"},
    "line_thin": {"color": "#a8a8a8", "lw": 0.8, "ls": "-"},
    "virtual": {"color": "#d0d0d0", "lw": 0.6, "ls": ":"},
    "stop_line": {"color": "#b0b0b0", "lw": 1.0, "ls": "-"},
}


@dataclass(frozen=True)
class MapLine:
    kind: str
    dashed: bool
    points: np.ndarray


def read_osm_xy(path: Path) -> list[MapLine]:
    root = ET.parse(path).getroot()
    nodes = {node.get("id"): (float(node.get("x")), float(node.get("y"))) for node in root.iter("node")}
    lines = []
    for way in root.iter("way"):
        tags = {tag.get("k"): tag.get("v") for tag in way.iter("tag")}
        kind = tags.get("type", "")
        if kind not in LINE_STYLES:
            continue
        refs = [nd.get("ref") for nd in way.iter("nd") if nd.get("ref") in nodes]
        if len(refs) >= 2:
            lines.append(MapLine(kind, tags.get("subtype") == "dashed", np.array([nodes[r] for r in refs])))
    return lines


class MapStore:
    def __init__(self, raw_dir: Path):
        self.files = {p.stem: p for p in Path(raw_dir).rglob("*.osm_xy") if "__MACOSX" not in p.parts}

    @lru_cache(maxsize=32)
    def lines(self, location: str) -> tuple[MapLine, ...]:
        path = self.files.get(location)
        return tuple(read_osm_xy(path)) if path else ()
