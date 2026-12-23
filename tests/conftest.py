from __future__ import annotations

import pytest

from qml_app.config import AppConfig
from qml_app.utils.config_utils import build_app_config


@pytest.fixture
def small_config(tmp_path) -> AppConfig:
    return build_app_config(
        {
            "data": {"n_samples": 60},
            "model": {"alignment_steps": 5},
            "training": {"epochs": 2, "device": "cpu"},
            "evaluation": {"save_path": str(tmp_path / "artifacts")},
            "benchmark": {"seeds": [1, 2]},
        }
    )
