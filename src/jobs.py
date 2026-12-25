from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .utils import format_seconds, log


@dataclass
class Job:
    name: str
    args: list[str]


def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def run_parallel(jobs: list[Job], log_dir: Path, jobs_per_gpu: int = 2) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    gpus = gpu_count()
    slots = [str(g) for _ in range(jobs_per_gpu) for g in range(gpus)] or [""]
    threads = str(max(1, (os.cpu_count() or 1) // len(slots)))
    pending, running, failed = list(jobs), [], []
    started = time.perf_counter()
    while pending or running:
        while pending and slots:
            job, gpu = pending.pop(0), slots.pop(0)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
            if gpu:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            handle = open(log_dir / f"{job.name}.log", "w", encoding="utf-8")
            process = subprocess.Popen([sys.executable, *job.args], stdout=handle, stderr=subprocess.STDOUT, env=env)
            running.append((job, gpu, process, handle))
            log(f"started {job.name}" + (f" on GPU {gpu}" if gpu else ""))
        time.sleep(5)
        for item in list(running):
            job, gpu, process, handle = item
            if process.poll() is None:
                continue
            handle.close()
            running.remove(item)
            slots.append(gpu)
            status = "finished" if process.returncode == 0 else f"FAILED (exit {process.returncode})"
            log(f"{status}: {job.name} [{format_seconds(time.perf_counter() - started)} elapsed]")
            if process.returncode != 0:
                failed.append(job.name)
                tail = (log_dir / f"{job.name}.log").read_text(encoding="utf-8", errors="replace")[-3000:]
                print(tail, flush=True)
    if failed:
        raise RuntimeError(f"Jobs failed: {failed} (see {log_dir})")


def passthrough(args: argparse.Namespace) -> list[str]:
    out = ["--config", str(args.config)]
    if args.synthetic:
        out.append("--synthetic")
    if args.overrides_file:
        out += ["--overrides_file", str(args.overrides_file)]
    for group in args.overrides:
        out += ["--set", *group]
    return out
