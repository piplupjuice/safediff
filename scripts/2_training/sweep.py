from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import add_common_args, config_from_args
from src.jobs import Job, passthrough, run_parallel
from src.reporting import save_table
from src.utils import load_json, log, save_json


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Short hyperparameter sweep on the validation split (seed 0) for both models.'))
    parser.add_argument("--jobs_per_gpu", type=int, default=2)
    parser.add_argument("--models", nargs="+", default=["diffusion", "gru"], choices=["diffusion", "gru"])
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    sweep_dir = paths.sweep_dir
    jobs, settings = [], {}
    for model in args.models:
        epochs = cfg.sweep[f"epochs_{model}"]
        for i, overrides in enumerate(cfg.sweep[model]):
            name = f"{model}_{i}"
            settings[name] = (model, dict(overrides))
            sets = [f"{key}={json.dumps(value)}" for key, value in overrides.items()]
            jobs.append(Job(f"sweep_{name}", [str(Path(__file__).resolve().parent / f"train_{model}.py"), *passthrough(args),
                                              "--set", *sets, "--seed", "0", "--epochs", str(epochs),
                                              "--run_dir", str(sweep_dir / name)]))
    run_parallel(jobs, sweep_dir / "logs", args.jobs_per_gpu)

    rows = []
    for name, (model, overrides) in settings.items():
        summary = load_json(sweep_dir / name / "summary.json")
        rows.append({"model": model, "run": name, "overrides": json.dumps(overrides),
                     "val_score": summary["best_score"], "best_epoch": summary["best_epoch"],
                     "train_minutes": summary["train_seconds"] / 60, "parameters": summary["parameters"]})
    frame = pd.DataFrame(rows)
    best: dict = {}
    for model, group in frame.groupby("model"):
        winner = group.loc[group.val_score.idxmin()]
        best.update(json.loads(winner.overrides))
        log(f"best {model}: {winner.overrides} (val score {winner.val_score:.4f})")
    pretty = frame.assign(val_score=frame.val_score.round(4), train_minutes=frame.train_minutes.round(1))
    save_table(frame, pretty, sweep_dir, "sweep_results")
    save_json(best, sweep_dir / "best_overrides.json")
    log(f"Wrote {sweep_dir / 'best_overrides.json'}")


if __name__ == "__main__":
    main()
