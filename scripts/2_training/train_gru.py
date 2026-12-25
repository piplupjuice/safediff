from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import add_common_args, add_training_args, config_from_args
from src.dataset import WindowTensors, load_split, load_stats
from src.inference import build_gru
from src.training import FitConfig, fit, gru_evaluator
from src.utils import environment_summary, log, save_json, select_device, set_seed


def main() -> None:
    parser = add_training_args(add_common_args(argparse.ArgumentParser(description='Train the GRU world model that forecasts the neighbours.')))
    args = parser.parse_args()
    cfg, paths = config_from_args(args)
    gcfg = cfg.gru
    set_seed(args.seed)
    device = select_device(args.device)
    stats = load_stats(paths.processed_dir)
    train = WindowTensors(load_split(paths.processed_dir, "train"), device)
    val = WindowTensors(load_split(paths.processed_dir, "val"), device)
    model = build_gru(cfg, stats).to(device)
    run_dir = args.run_dir or paths.checkpoints_dir / f"gru_seed{args.seed}"
    log(f"GRU seed={args.seed} device={device} train={len(train)} val={len(val)} -> {run_dir}")

    fit_cfg = FitConfig(epochs=args.epochs or gcfg.epochs, batch_size=args.batch_size or gcfg.batch_size,
                        lr=gcfg.lr, weight_decay=gcfg.weight_decay, warmup_steps=gcfg.warmup_steps,
                        grad_clip=gcfg.grad_clip, eval_every=gcfg.eval_every, ema_decay=None,
                        amp=args.amp, resume=args.resume, seed=args.seed, deadline=args.deadline)
    evaluator = gru_evaluator(val, 1024, cfg.data.fut_len, cfg.data.dt)
    meta = {"kind": "gru", "model_cfg": gcfg.to_dict(), "fut_len": cfg.data.fut_len, "dt": cfg.data.dt,
            "pos_std": stats["pos_std"], "vel_std": stats["vel_std"], "seed": args.seed,
            "synthetic": paths.synthetic}
    save_json({"config": cfg.to_dict(), "fit": vars(fit_cfg), "environment": environment_summary()},
              run_dir / "run_config.json")
    summary = fit(model, train, fit_cfg, evaluator, run_dir, meta, lambda m, batch: m.loss(batch))
    log(f"Done: best val ADE={summary['best_score']:.3f} m at epoch {summary['best_epoch']}")


if __name__ == "__main__":
    main()
