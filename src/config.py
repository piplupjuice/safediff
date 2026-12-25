from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")


class Config(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(f"Config has no key '{name}'") from error

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _coerce(new: Any, old: Any) -> Any:
    if isinstance(new, str) and isinstance(old, (int, float)) and not isinstance(old, bool):
        try:
            return type(old)(float(new)) if isinstance(old, int) and float(new).is_integer() else float(new)
        except ValueError:
            return new
    return new


def apply_override(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"Unknown config section '{key}' in override '{dotted_key}'")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key '{dotted_key}'")
    node[keys[-1]] = _wrap(_coerce(value, node[keys[-1]]))


def load_config(
    path: str | Path | None = None,
    overrides: Iterable[str] = (),
    override_dict: dict[str, Any] | None = None,
) -> Config:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as handle:
        cfg = _wrap(yaml.safe_load(handle))
    for key, value in (override_dict or {}).items():
        apply_override(cfg, key, value)
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        apply_override(cfg, key.strip(), yaml.safe_load(text))
    return cfg


def is_kaggle() -> bool:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return True
    return sys.platform.startswith("linux") and KAGGLE_WORKING.is_dir() and KAGGLE_INPUT.is_dir()


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    processed_dir: Path
    output_dir: Path
    synthetic: bool = False

    @property
    def checkpoints_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def cache_dir(self) -> Path:
        return self.output_dir / "cache"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    @property
    def data_report_dir(self) -> Path:
        return self.output_dir / "data_validation"

    @property
    def sweep_dir(self) -> Path:
        return self.output_dir / "sweep"

    def ensure(self) -> "Paths":
        for folder in (self.processed_dir, self.output_dir, self.checkpoints_dir, self.cache_dir,
                       self.tables_dir, self.figures_dir, self.logs_dir, self.data_report_dir):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def resolve_paths(cfg: Config, synthetic: bool = False) -> Paths:
    kaggle = is_kaggle()

    def pick(value: Any, local_default: Path, kaggle_default: Path) -> Path:
        if value not in (None, "", "auto"):
            return Path(value).expanduser()
        return kaggle_default if kaggle else local_default

    output = pick(cfg.paths.output_dir, PROJECT_ROOT / "outputs", KAGGLE_WORKING / "outputs")
    processed = pick(cfg.paths.processed_dir, PROJECT_ROOT / "data" / "processed",
                     KAGGLE_WORKING / "data" / "processed")
    if synthetic:
        return Paths(raw_dir=processed.parent / "synthetic_raw", processed_dir=processed / "synthetic",
                     output_dir=output / "synthetic", synthetic=True)
    raw = pick(cfg.paths.raw_data_dir, PROJECT_ROOT / "data" / "raw", KAGGLE_INPUT)
    return Paths(raw_dir=raw, processed_dir=processed / "interaction", output_dir=output, synthetic=False)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    parser.add_argument("--set", dest="overrides", action="append", default=[], nargs="+",
                        metavar="KEY=VALUE", help="override config values, e.g. --set diffusion.epochs=5")
    parser.add_argument("--overrides_file", type=Path, default=None,
                        help="JSON file of {dotted.key: value} overrides (e.g. from the sweep)")
    parser.add_argument("--synthetic", action="store_true",
                        help="use generated scenes instead of INTERACTION (end-to-end smoke test)")
    return parser


def add_training_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None, help="override the config epochs")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="continue from <run_dir>/last.pt")
    parser.add_argument("--amp", action="store_true", help="mixed precision (CUDA only; default FP32)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--deadline", type=float, default=None,
                        help="unix time by which training must end (stops early after a final evaluation)")
    parser.add_argument("--run_dir", type=Path, default=None, help="default: outputs/checkpoints/<model>_seed<s>")
    return parser


def config_from_args(args: argparse.Namespace) -> tuple[Config, Paths]:
    override_dict = None
    if args.overrides_file is not None and Path(args.overrides_file).is_file():
        override_dict = json.loads(Path(args.overrides_file).read_text(encoding="utf-8"))
    flat = [item for group in args.overrides for item in group]
    cfg = load_config(args.config, flat, override_dict)
    return cfg, resolve_paths(cfg, synthetic=args.synthetic).ensure()
