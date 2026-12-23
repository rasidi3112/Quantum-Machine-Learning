"""One seeded run of one model: train, evaluate, persist and reload."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import torch

from qml_app.config import AppConfig, KernelType
from qml_app.data import DataSplits, Split, prepare_data
from qml_app.evaluation import compute_metrics, plot_diagnostics, write_json
from qml_app.models import (
    Classifier,
    Embedding,
    HybridVariationalClassifier,
    QuantumKernelClassifier,
    build_classical_svm,
    build_logistic_regression,
)
from qml_app.training import train_network
from qml_app.utils.config_utils import load_config, save_config
from qml_app.utils.seed import set_global_seed

NETWORKS: dict[str, Embedding] = {
    "vqc": "quantum",
    "vqc-frozen": "frozen",
    "vqc-classical": "classical",
    "mlp": "none",
}
KERNELS: dict[str, KernelType | None] = {
    "kernel": None,
    "kernel-angle": "angle",
    "kernel-adaptive": "adaptive",
}
_CLASSICAL = {"svm": build_classical_svm, "logreg": build_logistic_regression}

MODEL_LABELS = {
    "vqc": "Hybrid VQC",
    "vqc-frozen": "VQC, frozen circuit",
    "vqc-classical": "VQC, classical layer",
    "mlp": "MLP",
    "kernel": "QSVM (configured)",
    "kernel-angle": "QSVM (angle)",
    "kernel-adaptive": "QSVM (adaptive ZZ)",
    "svm": "Classical RBF-SVM",
    "logreg": "Logistic regression",
}


def model_labels(cfg: AppConfig) -> dict[str, str]:
    """Display names, with the configured kernel type spelled out."""
    names = {"zz": "ZZFeatureMap", "angle": "angle", "adaptive": "adaptive ZZ"}
    return MODEL_LABELS | {"kernel": f"QSVM ({names[cfg.model.kernel_type]})"}


@dataclass
class RunResult:
    model: str
    seed: int
    metrics: dict[str, float]
    train_seconds: float
    details: dict[str, float] = field(default_factory=dict)


def validate_model_name(name: str) -> str:
    name = name.lower()
    if name not in MODEL_LABELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_LABELS)}.")
    return name


def fit_model(
    model: str, cfg: AppConfig, splits: DataSplits, seed: int
) -> tuple[Classifier, dict[str, float]]:
    """Fit one model; returns it with its epochs or kernel diagnostics."""
    set_global_seed(seed)
    if model in NETWORKS:
        network = HybridVariationalClassifier(cfg.data.n_qubits, cfg.model, NETWORKS[model])
        history = train_network(network, splits, cfg.training, seed)
        return network, {"epochs": len(history["train_loss"])}
    if model in KERNELS:
        qsvm = QuantumKernelClassifier(cfg.data.n_qubits, cfg.model, KERNELS[model], seed)
        qsvm.fit(splits.train.features, splits.train.labels)
        assert qsvm.diagnostics is not None
        return qsvm, qsvm.diagnostics.to_dict()
    return _CLASSICAL[model](cfg.model).fit(splits.train.features, splits.train.labels), {}


def run_directory(cfg: AppConfig, model: str, seed: int) -> Path:
    return Path(cfg.evaluation.save_path) / model / f"seed_{seed}"


def _save(estimator: Classifier, details: dict[str, float], path: Path) -> None:
    if isinstance(estimator, HybridVariationalClassifier):
        torch.save(estimator.state_dict(), path / "weights.pt")
    elif isinstance(estimator, QuantumKernelClassifier):
        estimator.save(path)
        bandwidth = np.asarray(estimator.kernel.bandwidth).tolist()
        history = estimator.alignment_history
        write_json(
            details | {"bandwidth": bandwidth, "alignment_history": history},
            path / "kernel_diagnostics.json",
        )
    else:
        joblib.dump(estimator, path / "model.pkl")


def _load(model: str, cfg: AppConfig, seed: int, path: Path) -> Classifier:
    if model in NETWORKS:
        network = HybridVariationalClassifier(cfg.data.n_qubits, cfg.model, NETWORKS[model])
        network.load_state_dict(
            torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        )
        return network
    if model in KERNELS:
        qsvm = QuantumKernelClassifier(cfg.data.n_qubits, cfg.model, KERNELS[model], seed)
        return qsvm.load(path)
    return joblib.load(path / "model.pkl")


def _evaluate_scores(split: Split, scores: np.ndarray, path: Path, title: str) -> dict[str, float]:
    metrics = compute_metrics(split.labels, scores)
    write_json(metrics, path / "metrics.json")
    np.save(path / "test_scores.npy", scores)
    plot_diagnostics(split.labels, scores, path / "diagnostics.png", title)
    return metrics


def evaluate_run(model: str, cfg: AppConfig, seed: int) -> dict[str, float]:
    """Evaluate a saved run on its test split, using the configuration it was trained with."""
    model = validate_model_name(model)
    path = run_directory(cfg, model, seed)
    config_path = path / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"No trained '{model}' run for seed {seed} in {path}.")
    run_cfg = load_config(config_path)
    set_global_seed(seed)
    test = prepare_data(run_cfg.data, seed).test
    scores = _load(model, run_cfg, seed, path).decision_function(test.features)
    return _evaluate_scores(test, scores, path, f"{model_labels(run_cfg)[model]}, seed {seed}")


def train_run(model: str, cfg: AppConfig, seed: int) -> tuple[float, dict[str, float]]:
    """Train and save one model; returns the training time and model details."""
    model = validate_model_name(model)
    path = run_directory(cfg, model, seed)
    path.mkdir(parents=True, exist_ok=True)
    splits = prepare_data(cfg.data, seed)
    start = time.perf_counter()
    estimator, details = fit_model(model, cfg, splits, seed)
    elapsed = time.perf_counter() - start
    _save(estimator, details, path)
    save_config(cfg, path / "config.yaml")
    return elapsed, details


def run_experiment(model: str, cfg: AppConfig, seed: int) -> RunResult:
    """Train one model and evaluate it from its saved artifacts."""
    elapsed, details = train_run(model, cfg, seed)
    return RunResult(model, seed, evaluate_run(model, cfg, seed), elapsed, details)
