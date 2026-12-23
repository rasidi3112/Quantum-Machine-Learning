"""Dataset creation, stratified splitting and leakage-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from qml_app.config import DataConfig

_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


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


def _load_raw(cfg: DataConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if cfg.dataset == "moons":
        x, y = make_moons(n_samples=cfg.n_samples, noise=cfg.noise, random_state=seed)
    elif cfg.dataset == "circles":
        x, y = make_circles(n_samples=cfg.n_samples, noise=cfg.noise, factor=0.5, random_state=seed)
    else:
        x, y = load_breast_cancer(return_X_y=True)
    return x.astype(np.float64), y.astype(np.int64)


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


def _pad_to_qubits(x: np.ndarray, n_qubits: int) -> np.ndarray:
    return np.pad(x, ((0, 0), (0, n_qubits - x.shape[1])))


def prepare_data(cfg: DataConfig, seed: int) -> DataSplits:
    """Create train/val/test splits with one feature per qubit.

    ``cfg.random_state`` overrides ``seed`` when set. Preprocessing is fitted on
    the training split only.
    """
    data_seed = seed if cfg.random_state is None else cfg.random_state
    x, y = _load_raw(cfg, data_seed)

    # Integer sizes avoid the off-by-one errors of nested fractional splits.
    n_test = round(len(y) * cfg.test_size)
    n_val = round(len(y) * cfg.val_size)
    x_rest, x_test, y_rest, y_test = train_test_split(
        x, y, test_size=n_test, random_state=data_seed, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest, y_rest, test_size=n_val, random_state=data_seed, stratify=y_rest
    )

    preprocessor = _build_preprocessor(cfg, x.shape[1], data_seed).fit(x_train)

    def transform(features: np.ndarray) -> np.ndarray:
        return _pad_to_qubits(preprocessor.transform(features), cfg.n_qubits)

    return DataSplits(
        train=Split(transform(x_train), y_train),
        val=Split(transform(x_val), y_val),
        test=Split(transform(x_test), y_test),
    )


def make_loader(split: Split, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    dataset = TensorDataset(
        torch.as_tensor(split.features, dtype=torch.float32),
        torch.as_tensor(split.labels, dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
