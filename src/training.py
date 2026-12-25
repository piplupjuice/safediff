from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from .dataset import WindowTensors
from .metrics import displacement_errors, min_of_k_errors
from .models.constant_velocity import neighbour_cv_forecast
from .models.diffusion_unet import TrajectoryDiffusion
from .models.gru_world_model import GRUWorldModel
from .utils import (EMA, CsvLogger, atomic_torch_save, count_parameters, format_seconds, log, save_json,
                    warmup_cosine_schedule)


@dataclass
class FitConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    eval_every: int
    ema_decay: float | None
    amp: bool
    resume: bool
    seed: int
    deadline: float | None = None


def fit(model: nn.Module, train: WindowTensors, fit_cfg: FitConfig, evaluate: Callable[[nn.Module], dict],
        run_dir: Path, meta: dict, loss_fn: Callable[[nn.Module, dict], torch.Tensor]) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    use_amp = fit_cfg.amp and device.type == "cuda"
    steps_per_epoch = math.ceil(len(train) / fit_cfg.batch_size)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=fit_cfg.lr, weight_decay=fit_cfg.weight_decay,
                                  fused=device.type == "cuda")
    scheduler = warmup_cosine_schedule(optimizer, fit_cfg.warmup_steps, fit_cfg.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, fit_cfg.ema_decay) if fit_cfg.ema_decay else None
    start_epoch, best_score, best_epoch, elapsed = 0, float("inf"), -1, 0.0

    last_path = run_dir / "last.pt"
    if fit_cfg.resume and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        start_epoch, best_score, best_epoch, elapsed = (state["epoch"] + 1, state["best_score"],
                                                        state["best_epoch"], state["elapsed"])
        log(f"Resumed {run_dir.name} at epoch {start_epoch}")
    logger = CsvLogger(run_dir / "train_log.csv", resume=fit_cfg.resume and start_epoch > 0)
    meta = {**meta, "parameters": count_parameters(model)}
    generator = torch.Generator().manual_seed(fit_cfg.seed)
    for _ in range(start_epoch):
        torch.randperm(len(train), generator=generator)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    eval_seconds, n_evals, stopped_early, epoch_seconds = 0.0, 0, False, None
    for epoch in range(start_epoch, fit_cfg.epochs):
        tic = time.perf_counter()
        model.train()
        loss_sum, n_steps = torch.zeros((), device=device), 0
        for batch in train.iterate(fit_cfg.batch_size, shuffle=True, generator=generator):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model, batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), fit_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.detach().float()
            n_steps += 1
        train_loss = float(loss_sum) / max(n_steps, 1)
        epoch_seconds = time.perf_counter() - tic
        elapsed += epoch_seconds
        row = {"epoch": epoch + 1, "train_loss": train_loss, "lr": scheduler.get_last_lr()[0]}
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"{run_dir.name}: non-finite training loss at epoch {epoch + 1}")

        eval_estimate = eval_seconds / n_evals if n_evals else 2 * epoch_seconds
        if (fit_cfg.deadline is not None and epoch + 1 < fit_cfg.epochs
                and time.time() + 1.2 * epoch_seconds + 1.5 * eval_estimate > fit_cfg.deadline):
            stopped_early = True
            log(f"{run_dir.name}: stopping after epoch {epoch + 1} to meet the time budget")

        is_eval = (epoch + 1) % fit_cfg.eval_every == 0 or epoch + 1 == fit_cfg.epochs or stopped_early
        if is_eval:
            eval_model = ema.model if ema is not None else model
            eval_model.eval()
            eval_tic = time.perf_counter()
            metrics = evaluate(eval_model)
            eval_seconds += time.perf_counter() - eval_tic
            n_evals += 1
            row.update({f"val_{k}": v for k, v in metrics.items()})
            if metrics["score"] < best_score:
                best_score, best_epoch = metrics["score"], epoch + 1
                atomic_torch_save({"model": model.state_dict(),
                                   "ema_model": ema.model.state_dict() if ema is not None else None,
                                   "meta": meta, "epoch": epoch + 1, "score": best_score}, run_dir / "best.pt")
        row["elapsed_s"] = round(elapsed, 1)
        logger.write(row)
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "ema": ema.state_dict() if ema is not None else None, "epoch": epoch,
                           "best_score": best_score, "best_epoch": best_epoch, "elapsed": elapsed,
                           "meta": meta}, last_path)
        shown = " ".join(f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float) and k != "lr")
        log(f"{run_dir.name} epoch {epoch + 1}/{fit_cfg.epochs} {shown} "
            f"best={best_score:.4f}@{best_epoch} [{format_seconds(elapsed)}]")
        if stopped_early:
            break

    epochs_done = (epoch + 1) if fit_cfg.epochs > start_epoch else start_epoch
    summary = {"best_epoch": best_epoch, "best_score": best_score, "epochs": fit_cfg.epochs,
               "epochs_completed": epochs_done, "stopped_early_for_time": stopped_early,
               "seconds_per_epoch": round(elapsed / max(epochs_done, 1), 2),
               "eval_seconds_total": round(eval_seconds, 1), "evaluations": n_evals,
               "train_seconds": round(elapsed, 1), "parameters": meta["parameters"],
               "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / 2 ** 20
                                      if device.type == "cuda" else None)}
    save_json(summary, run_dir / "summary.json")
    return summary


def diffusion_evaluator(val: WindowTensors, subset_size: int, num_samples: int, batch_size: int,
                        seed: int) -> Callable[[nn.Module], dict]:
    rng = np.random.default_rng(seed)
    subset = np.sort(rng.choice(len(val), size=min(subset_size, len(val)), replace=False))

    @torch.no_grad()
    def evaluate(model: TrajectoryDiffusion) -> dict:
        devices = [val.device.index or 0] if val.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            losses = [model.loss(batch).item() for batch in val.iterate(batch_size)]
        ade, fde = [], []
        for b, start in enumerate(range(0, len(subset), batch_size)):
            batch = val.batch(subset[start:start + batch_size])
            generator = torch.Generator(device=val.device).manual_seed(seed * 7919 + b)
            candidates, _ = model.sample(batch, num_samples, generator)
            errors = min_of_k_errors(candidates, batch["ego_fut"])
            ade.append(errors["min_ade"])
            fde.append(errors["min_fde"])
        min_ade = float(torch.cat(ade).mean())
        return {"denoise_loss": float(np.mean(losses)), "min_ade": min_ade,
                "min_fde": float(torch.cat(fde).mean()), "score": min_ade}

    return evaluate


def gru_evaluator(val: WindowTensors, batch_size: int, fut_len: int, dt: float) -> Callable[[nn.Module], dict]:
    def errors_for(forecaster: Callable[[dict], torch.Tensor]) -> dict:
        totals = None
        for batch in val.iterate(batch_size):
            mask = batch["nbr_fut_mask"] & batch["nbr_valid"][:, :, None]
            part = displacement_errors(forecaster(batch), batch["nbr_fut"], mask, reduce=False)
            totals = part if totals is None else {k: totals[k] + part[k] for k in totals}
        return {"ade": totals["ade_sum"] / max(totals["ade_count"], 1),
                "fde": totals["fde_sum"] / max(totals["fde_count"], 1)}

    with torch.no_grad():
        cv = errors_for(lambda batch: neighbour_cv_forecast(batch, fut_len, dt))

    @torch.no_grad()
    def evaluate(model: GRUWorldModel) -> dict:
        gru = errors_for(model)
        return {"ade": gru["ade"], "fde": gru["fde"], "cv_ade": cv["ade"], "cv_fde": cv["fde"], "score": gru["ade"]}

    return evaluate
