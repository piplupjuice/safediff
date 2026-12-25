from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.config import add_common_args, config_from_args
from src.data_checks import run_data_checks
from src.dataset import load_split
from src.maps import MapStore
from src.preprocessing import SPLITS, prepare_dataset
from src.synthetic import generate_synthetic_dataset
from src.utils import log, save_json
from src.visualize import Scene, plot_data_examples


def pick_examples(data, count: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    a = data.arrays
    eligible = np.flatnonzero(a["is_moving"] & (a["nbr_valid"].sum(1) >= 2))
    by_location = {loc: rng.permutation(eligible[a["location_idx"][eligible] == loc])
                   for loc in np.unique(a["location_idx"][eligible])}
    chosen, round_ = [], 0
    while len(chosen) < count and any(round_ < len(v) for v in by_location.values()):
        for indices in by_location.values():
            if round_ < len(indices) and len(chosen) < count:
                chosen.append(int(indices[round_]))
        round_ += 1
    return chosen


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Turn INTERACTION (or synthetic) track files into train/val/test windows.'))
    parser.add_argument("--regenerate", action="store_true", help="re-create synthetic raw files")
    args = parser.parse_args()
    cfg, paths = config_from_args(args)

    if args.synthetic:
        existing = list(paths.raw_dir.rglob("vehicle_tracks_*.csv")) if paths.raw_dir.exists() else []
        if args.regenerate or not existing:
            syn = cfg.synthetic
            files = generate_synthetic_dataset(paths.raw_dir, syn.locations, syn.recordings_per_location,
                                               syn.duration_s, syn.seed)
            log(f"Generated {len(files)} synthetic recordings in {paths.raw_dir}")

    log(f"Preprocessing {paths.raw_dir} -> {paths.processed_dir}")
    result = prepare_dataset(cfg, paths.raw_dir, paths.processed_dir, log)
    save_json(result["stats"], paths.processed_dir / "stats.json")
    save_json(result["splits"], paths.processed_dir / "splits.json")
    save_json(result["summary"], paths.processed_dir / "summary.json")
    save_json(cfg.to_dict(), paths.processed_dir / "config_used.json")

    splits = {split: load_split(paths.processed_dir, split) for split in SPLITS}
    report = run_data_checks(splits, cfg)
    report["summary"] = result["summary"]
    report["stats"] = result["stats"]
    save_json(report, paths.data_report_dir / "data_checks.json")

    examples = pick_examples(splits["train"], 10, cfg.seed)
    scenes = [Scene.from_split(splits["train"], i) for i in examples]
    plot_data_examples(scenes, MapStore(paths.raw_dir), paths.data_report_dir / "preprocessing_examples.png",
                       synthetic=paths.synthetic)

    summary = result["summary"]
    log("Windows per split: " + ", ".join(f"{k}={v}" for k, v in summary["windows"].items()))
    for row in summary["per_location"]:
        log(f"  {row['location']:<26} train={row['train_windows']:>6} val={row['val_windows']:>6} "
            f"test={row['test_windows']:>6}  recordings {row['train_recordings']}/{row['val_recordings']}/"
            f"{row['test_recordings']}")
    for split in SPLITS:
        r = report[split]
        log(f"  {split}: recorded-ego overlap rate={r['recorded_ego_overlap_rate']:.4f} "
            f"gap<1m={r['recorded_ego_gap_below_1m_rate']:.4f} mean neighbours={r['mean_neighbours']:.2f} "
            f"velocity check median={r['velocity_vs_position_median_error_mps']:.3f} m/s")
    log(f"Stats: {result['stats']}")
    log("Data checks passed.")


if __name__ == "__main__":
    main()
