"""Configuration system: nested dataclasses, CLI overrides, YAML I/O."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    dataset: str = "checkerboard"
    batch_size: int = 2048
    img_size: int = 32
    in_channels: int = 1


@dataclass
class ModelConfig:
    arch: str = "mlp"  # mlp | conv | conv-deep | dit | dit-tiny | dit-small
    noise_dim: int = 32
    hidden_dim: int = 256
    out_dim: int = 2  # 2 for toy, C*H*W for images (set automatically)
    noise_dist: str = "normal"  # normal | uniform
    noise_scale: list[float] = field(
        default_factory=list
    )  # per-dim scale (empty = all 1.0)
    use_style_embed: bool = False  # DIT only: per-sample stochastic style conditioning
    final_activation: str = (
        "tanh"  # tanh | sigmoid (sigmoid for [0,1] data like dSprites)
    )
    use_groupnorm: bool = False  # conv-simple: replace BatchNorm with GroupNorm


@dataclass
class CatConfig:
    n_categoricals: int = 1
    n_classes: str = "2"  # single int or comma-separated per-factor, e.g. "8,2"

    def parse_classes(self) -> list[int]:
        """Parse n_classes into per-factor list of ints.

        Accepts int, str("2"), or str("8,2") formats.
        """
        nc = self.n_classes
        if isinstance(nc, int):
            return [nc] * self.n_categoricals
        parts = [int(x.strip()) for x in str(nc).split(",")]
        if len(parts) == 1:
            return parts * self.n_categoricals
        assert (
            len(parts) == self.n_categoricals
        ), f"n_classes has {len(parts)} entries but n_categoricals={self.n_categoricals}"
        return parts


@dataclass
class DriftConfig:
    mode: str = (
        "wta"  # base | wta | wta_repel | wta_soft | wta_local | wta_factorial | wta_factorial_soft | cohesion | cohesion_factorial | cohesion_residual
    )
    temperatures: list[float] = field(default_factory=lambda: [0.2])
    normalize_each_V: bool = False
    feature_space: str = "l2"  # l2 | raw
    diversity_strength: float = 0.0  # weight for spread-matching loss (0 = disabled)
    intra_repel_strength: float = 0.5  # H1 wta_repel: intra-class K_B repulsion weight
    assign_temp: float = 0.5  # H2 wta_soft: soft assignment temp (× drift temp)


@dataclass
class CohesionConfig:
    cohesion_strength: float = 0.1  # attract same-code particles toward centroid
    separation_strength: float = 0.0  # repel diff-code particles from centroid


@dataclass
class TrainingConfig:
    steps: int = 5000
    lr: float = 1e-3
    gen_batch_size: int = 2048
    ema_decay: float = 0.999
    warmup_steps: int = 0
    grad_clip: float = 0.0
    seed: int = 42


@dataclass
class LoggingConfig:
    wandb_project: str = ""
    wandb_entity: str = ""
    wandb_group: str = ""  # experiment name (e.g. 007_fid_baseline)
    wandb_name: str = ""  # sub-experiment name (e.g. conv_T0.2)
    log_interval: int = 100
    viz_interval: int = 500
    save_interval: int = 2000
    output_dir: str = "outputs"


@dataclass
class MetricsConfig:
    eval_interval: int = 2000  # tier-2: separation_score, NMI, per-class stats
    fid_interval: int = 0  # 0=disabled, -1=end-only, N=every N steps
    fid_n_samples: int = 10000
    compute_nmi: bool = False  # requires ground-truth labels (MNIST only)


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    categorical: CatConfig = field(default_factory=CatConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    cohesion: CohesionConfig = field(default_factory=CohesionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)


# ---------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------


def _config_to_dict(cfg: ExperimentConfig) -> dict:
    return asdict(cfg)


def save_config(cfg: ExperimentConfig, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(_config_to_dict(cfg), f, default_flow_style=False, sort_keys=False)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    return _dict_to_config(d)


def _dict_to_config(d: dict) -> ExperimentConfig:
    cfg = ExperimentConfig()
    for section_name in [f.name for f in fields(ExperimentConfig)]:
        section_cls = type(getattr(cfg, section_name))
        section_dict = d.get(section_name, {})
        if section_dict:
            valid = {f.name for f in fields(section_cls)}
            filtered = {k: v for k, v in section_dict.items() if k in valid}
            setattr(cfg, section_name, section_cls(**filtered))
    return cfg


# ---------------------------------------------------------------------------
# CLI parsing  (dot notation: --training.lr=2e-4)
# ---------------------------------------------------------------------------


def _set_nested(cfg: ExperimentConfig, key: str, value: str):
    """Set a nested config value using dot notation, e.g. 'training.lr'."""
    parts = key.split(".")
    if len(parts) != 2:
        raise ValueError(f"Expected dot notation 'section.field', got '{key}'")
    section_name, field_name = parts
    section = getattr(cfg, section_name, None)
    if section is None:
        raise ValueError(f"Unknown config section: '{section_name}'")
    if not hasattr(section, field_name):
        raise ValueError(f"Unknown field '{field_name}' in section '{section_name}'")

    # Cast to the declared type (use field annotation, not runtime value,
    # since YAML loading may coerce types e.g. str "2" → int 2)
    section_cls = type(section)
    field_type = {f.name: f.type for f in fields(section_cls)}.get(field_name)
    current = getattr(section, field_name)
    if field_type == "str" or field_type is str:
        parsed: Any = value
    elif isinstance(current, bool):
        parsed = value.lower() in ("true", "1", "yes")
    elif isinstance(current, int):
        parsed = int(value)
    elif isinstance(current, float):
        parsed = float(value)
    elif isinstance(current, list):
        # Parse comma-separated list of floats (empty string → empty list)
        if value.strip() == "":
            parsed = []
        else:
            parsed = [float(v.strip()) for v in value.strip("[]").split(",")]
    else:
        parsed = value
    setattr(section, field_name, parsed)


def parse_args(argv: list[str] | None = None) -> ExperimentConfig:
    """Parse CLI arguments: optional --config base YAML + dot-notation overrides."""
    parser = argparse.ArgumentParser(description="Drifting Auto-Encoder training")
    parser.add_argument(
        "--config", type=str, default=None, help="Base YAML config file"
    )
    args, remaining = parser.parse_known_args(argv)

    # Load base config
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = ExperimentConfig()

    # Apply overrides
    i = 0
    while i < len(remaining):
        arg = remaining[i]
        if "=" in arg:
            key, value = arg.lstrip("-").split("=", 1)
            _set_nested(cfg, key, value)
        elif arg.startswith("--") and i + 1 < len(remaining):
            key = arg.lstrip("-")
            value = remaining[i + 1]
            _set_nested(cfg, key, value)
            i += 1
        else:
            print(f"Warning: ignoring unknown argument '{arg}'", file=sys.stderr)
        i += 1

    return cfg
