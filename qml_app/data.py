"""Dataset creation, stratified splitting and leakage-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.datasets import load_breast_cancer, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from qml_app.config import DataConfig

_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

# breast_cancer is one fixed sample. Splits drawn with different seeds share rows, so the rows
# used for tuning are set aside once and never appear in an evaluation split.
_TUNING_POOL_SIZE = 171
_TUNING_POOL_SEED = 9000


@dataclass(frozen=True)
class Split:
    features: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class DataSplits:
    train: Split
    val: Split
    test: Split
    extra: Split | None = None

    @property
    def scoring(self) -> Split:
        """The largest held-out set: the extra test samples if there are any."""
        return self.test if self.extra is None else self.extra


def _generate(cfg: DataConfig, n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if cfg.dataset == "moons":
        return make_moons(n_samples=n_samples, noise=cfg.noise, random_state=seed)
    return make_circles(n_samples=n_samples, noise=cfg.noise, factor=0.5, random_state=seed)


def _load_breast_cancer(pool: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = load_breast_cancer(return_X_y=True)
    if pool == "all":
        return x, y
    evaluation, tuning = train_test_split(
        np.arange(len(y)), test_size=_TUNING_POOL_SIZE, random_state=_TUNING_POOL_SEED, stratify=y
    )
    rows = tuning if pool == "tuning" else evaluation
    return x[rows], y[rows]


def _split_indices(
    y: np.ndarray, cfg: DataConfig, seed: int, fold: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train, validation and test indices.

    With ``fold`` the test set is that fold of a cross-validation whose folds have the
    configured test size. Integer sizes avoid the off-by-one errors of nested fractions.
    """
    rows = np.arange(len(y))
    if fold is None:
        n_test = round(len(y) * cfg.test_size)
        rest, test = train_test_split(rows, test_size=n_test, random_state=seed, stratify=y)
    else:
        folds = StratifiedKFold(round(1 / cfg.test_size), shuffle=True, random_state=seed)
        rest, test = list(folds.split(rows, y))[fold]
    n_val = round(len(y) * cfg.val_size)
    train, val = train_test_split(rest, test_size=n_val, random_state=seed, stratify=y[rest])
    return train, val, test


def _build_preprocessor(cfg: DataConfig, n_inputs: int, seed: int) -> Pipeline:
    steps: list[tuple[str, object]] = [("scale", _SCALERS[cfg.feature_scaler]())]
    n_features = n_inputs
    if cfg.feature_expansion == "polynomial":
        expander = PolynomialFeatures(degree=cfg.expansion_degree, include_bias=False)
        n_features = expander.fit(np.zeros((1, n_inputs))).n_output_features_
        steps.append(("expand", expander))
    if n_features > cfg.n_qubits:
        steps.append(("reduce", PCA(n_components=cfg.n_qubits, random_state=seed)))
    return Pipeline(steps)


def prepare_data(cfg: DataConfig, seed: int, fold: int | None = None) -> DataSplits:
    """Create train/val/test splits with one feature per qubit.

    ``cfg.random_state`` overrides ``seed`` when set. Preprocessing, including the feature
    scale, is fitted on the training split only.
    """
    data_seed = seed if cfg.random_state is None else cfg.random_state
    if cfg.dataset == "breast_cancer":
        x, y = _load_breast_cancer(cfg.pool)
    else:
        x, y = _generate(cfg, cfg.n_samples, data_seed)
    train, val, test = _split_indices(y, cfg, data_seed, fold)

    preprocessor = _build_preprocessor(cfg, x.shape[1], data_seed).fit(x[train])
    factor = 1.0
    if cfg.feature_scale is not None:
        factor = cfg.feature_scale / np.sqrt((preprocessor.transform(x[train]) ** 2).mean())

    def split(features: np.ndarray, labels: np.ndarray) -> Split:
        reduced = factor * preprocessor.transform(features)
        padding = ((0, 0), (0, cfg.n_qubits - reduced.shape[1]))
        return Split(np.pad(reduced, padding), labels.astype(np.int64))

    extra = None
    if cfg.extra_test_samples:
        extra_seed = int(np.random.SeedSequence([data_seed, 1]).generate_state(1)[0])
        extra = split(*_generate(cfg, cfg.extra_test_samples, extra_seed))
    return DataSplits(*(split(x[rows], y[rows]) for rows in (train, val, test)), extra)


def bayes_accuracy(cfg: DataConfig, n_samples: int = 50_000, seed: int = 0) -> float:
    """Accuracy of the optimal classifier for a synthetic dataset.

    It compares the likelihoods of the two noiseless curves blurred by the known noise.
    """
    x, y = _generate(cfg, n_samples, seed)
    points, labels = _generate(replace(cfg, noise=0.0), 400, seed)
    log_density = -cdist(x, points, "sqeuclidean") / (2 * cfg.noise**2)
    scores = [logsumexp(log_density[:, labels == label], axis=1) for label in (0, 1)]
    return float(((scores[1] > scores[0]) == y).mean())


def make_loader(split: Split, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    dataset = TensorDataset(
        torch.as_tensor(split.features, dtype=torch.float32),
        torch.as_tensor(split.labels, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
