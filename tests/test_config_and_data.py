from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qml_app.config import AppConfig, DataConfig
from qml_app.data import prepare_data
from qml_app.utils.config_utils import build_app_config, load_config, save_config

DEFAULT = Path(__file__).parents[1] / "config" / "default.yaml"


def test_default_yaml_matches_code_defaults():
    assert load_config(DEFAULT) == AppConfig()


def test_config_round_trip(tmp_path):
    cfg = load_config(DEFAULT)
    save_config(cfg, tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml") == cfg


@pytest.mark.parametrize(
    "raw",
    [
        {"modle": {}},
        {"model": {"hiden_dim": 3}},
        {"model": {"kernel_type": "rbf"}},
        {"data": {"test_size": 0.9, "val_size": 0.2}},
        {"training": {"epochs": 0}},
    ],
)
def test_invalid_config_is_rejected(raw):
    with pytest.raises(ValueError):
        build_app_config(raw)


def test_paper_split_sizes_and_balance():
    splits = prepare_data(DataConfig(), seed=1001)
    assert (len(splits.train), len(splits.val), len(splits.test)) == (210, 30, 60)
    assert splits.test.labels.sum() == 30
    assert splits.train.features.shape == (210, 4)


def test_seed_controls_data_unless_random_state_is_fixed():
    a, b = (prepare_data(DataConfig(), s).train.features for s in (1, 2))
    assert not np.allclose(a, b)
    a, b = (prepare_data(DataConfig(random_state=7), s).train.features for s in (1, 2))
    np.testing.assert_array_equal(a, b)


def test_preprocessing_is_fitted_on_training_data_only():
    splits = prepare_data(DataConfig(), seed=1)
    np.testing.assert_allclose(splits.train.features.mean(axis=0), 0, atol=1e-9)
    assert abs(splits.test.features.mean(axis=0)).max() > 1e-3


def test_features_are_padded_when_fewer_than_qubits():
    splits = prepare_data(DataConfig(feature_expansion="none"), seed=1)
    assert splits.train.features.shape[1] == 4
    assert not splits.train.features[:, 2:].any()
