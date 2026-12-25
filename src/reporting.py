from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def mean_std(values: Sequence[float], scale: float = 1.0, digits: int = 2) -> str:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float) * scale
    if len(arr) == 0:
        return "n/a"
    if len(arr) == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{arr.mean():.{digits}f} ± {arr.std(ddof=1):.{digits}f}"


def ci_text(mean: float, low: float, high: float, scale: float = 1.0, digits: int = 2) -> str:
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean * scale:.{digits}f} [{low * scale:.{digits}f}, {high * scale:.{digits}f}]"


def save_table(frame: pd.DataFrame, pretty: pd.DataFrame, directory: Path, name: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / f"{name}.csv", index=False)
    text = markdown_table(pretty)
    (directory / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    return text
