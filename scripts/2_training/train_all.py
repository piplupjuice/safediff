from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import add_common_args, config_from_args
from src.jobs import Job, passthrough, run_parallel


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description='Train the diffusion model and the GRU for several seeds in parallel.'))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", default=["diffusion", "gru"], choices=["diffusion", "gru"])
    parser.add_argument("--jobs_per_gpu", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--deadline", type=float, default=None, help="unix time by which every run must end")
    args = parser.parse_args()
    _, paths = config_from_args(args)
    common = passthrough(args) + (["--resume"] if args.resume else []) + \
        (["--epochs", str(args.epochs)] if args.epochs else []) + \
        (["--deadline", str(args.deadline)] if args.deadline else [])
    jobs = [Job(f"train_{model}_seed{seed}", [str(Path(__file__).resolve().parent / f"train_{model}.py"), "--seed", str(seed), *common])
            for model in args.models for seed in args.seeds]
    run_parallel(jobs, paths.logs_dir, args.jobs_per_gpu)


if __name__ == "__main__":
    main()
