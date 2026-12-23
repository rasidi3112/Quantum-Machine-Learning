"""YAML loading and saving for :class:`qml_app.config.AppConfig`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import yaml

from qml_app.config import (
    AppConfig,
    BenchmarkConfig,
    DataConfig,
    EvaluationConfig,
    ModelConfig,
    TrainingConfig,
)

_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "model": ModelConfig,
    "training": TrainingConfig,
    "evaluation": EvaluationConfig,
    "benchmark": BenchmarkConfig,
}


def build_app_config(raw: dict[str, Any]) -> AppConfig:
    """Build a validated config, rejecting misspelled sections and keys."""
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}.")

    sections = {}
    for name, cls in _SECTIONS.items():
        values = raw.get(name) or {}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown key(s) in '{name}': {sorted(unknown)}.")
        sections[name] = cls(**values)
    return AppConfig(**sections)


def override(config: AppConfig, values: Mapping[str, Any]) -> AppConfig:
    """Copy of ``config`` with dotted keys such as ``data.feature_scale`` replaced."""
    raw = asdict(config)
    for key, value in values.items():
        section, name = key.split(".")
        raw[section][name] = value
    return build_app_config(raw)


def load_config(path: Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        return build_app_config(yaml.safe_load(stream) or {})


def save_config(config: AppConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(asdict(config), stream, sort_keys=False)
