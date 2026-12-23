from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qml_app.config import AppConfig, DataConfig
from qml_app.data import (
    _generate,
    _load_breast_cancer,
    _split_indices,
    bayes_accuracy,
    prepare_data,
)
from qml_app.utils.config_utils import build_app_config, load_config, save_config

DEFAULT = Path(__file__).parents[1] / "config" / "default.yaml"
POOLS = ("all", "tuning", "evaluation")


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
        {"data": {"feature_scale": 0}},
        {"data": {"dataset": "breast_cancer", "extra_test_samples": 10}},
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


def test_feature_scale_sets_training_rms_with_one_common_factor():
    raw = prepare_data(DataConfig(), seed=1)
    scaled = prepare_data(DataConfig(feature_scale=0.1), seed=1)
    assert np.sqrt((scaled.train.features**2).mean()) == pytest.approx(0.1)
    ratio = scaled.test.features / raw.test.features
    np.testing.assert_allclose(ratio, ratio[0, 0])


def test_extra_test_samples_are_new_and_change_nothing_else():
    plain = prepare_data(DataConfig(), seed=1)
    splits = prepare_data(DataConfig(extra_test_samples=500), seed=1)
    np.testing.assert_array_equal(plain.train.features, splits.train.features)
    assert plain.scoring is plain.test and splits.scoring is splits.extra
    assert len(splits.extra) == 500
    known = np.vstack([splits.train.features, splits.val.features, splits.test.features])
    distances = np.linalg.norm(splits.extra.features[:, None] - known[None], axis=-1)
    assert distances.min() > 1e-6


def test_tuning_and_evaluation_pools_share_no_rows():
    rows = {pool: {r.tobytes() for r in _load_breast_cancer(pool)[0]} for pool in POOLS}
    assert (len(rows["tuning"]), len(rows["evaluation"])) == (171, 398)
    assert not rows["tuning"] & rows["evaluation"]
    assert rows["tuning"] | rows["evaluation"] == rows["all"]


@pytest.mark.parametrize("dataset", ["moons", "breast_cancer"])
def test_folds_partition_the_data_with_the_configured_sizes(dataset):
    cfg = DataConfig(dataset=dataset, pool="tuning")
    _, y = _load_breast_cancer("tuning") if dataset == "breast_cancer" else _generate(cfg, 300, 1)
    folds = [_split_indices(y, cfg, 1, fold) for fold in range(5)]
    tested = np.concatenate([test for _, _, test in folds])
    np.testing.assert_array_equal(np.sort(tested), np.arange(len(y)))
    for train, val, test in folds:
        assert len({*train, *val, *test}) == len(train) + len(val) + len(test) == len(y)
        assert len(val) == round(0.1 * len(y))


def test_bayes_accuracy_bounds():
    noisy, clean = (bayes_accuracy(DataConfig(noise=n), 5_000) for n in (0.25, 0.05))
    assert 0.9 < noisy < 0.96
    assert clean > 0.999


def test_features_are_padded_when_fewer_than_qubits():
    splits = prepare_data(DataConfig(feature_expansion="none"), seed=1)
    assert splits.train.features.shape[1] == 4
    assert not splits.train.features[:, 2:].any()
