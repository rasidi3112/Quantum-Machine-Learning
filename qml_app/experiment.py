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
    HybridVariationalClassifier,
    QuantumKernelClassifier,
    build_classical_svm,
)
from qml_app.training import train_vqc
from qml_app.utils.config_utils import load_config, save_config
from qml_app.utils.seed import set_global_seed

MODEL_LABELS = {
    "vqc": "Hybrid VQC",
    "kernel": "QSVM (configured)",
    "kernel-angle": "QSVM (angle)",
    "kernel-adaptive": "QSVM (adaptive ZZ)",
    "svm": "Classical RBF-SVM",
}
_KERNEL_TYPES: dict[str, KernelType | None] = {
    "kernel": None,
    "kernel-angle": "angle",
    "kernel-adaptive": "adaptive",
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


def run_directory(cfg: AppConfig, model: str, seed: int) -> Path:
    return Path(cfg.evaluation.save_path) / model / f"seed_{seed}"


def _evaluate_scores(
    model: str,
    seed: int,
    split: Split,
    scores: np.ndarray,
    threshold: float,
    path: Path,
    label: str,
) -> dict[str, float]:
    metrics = compute_metrics(split.labels, scores, threshold)
    prefix = "kernel" if model.startswith("kernel") else model
    write_json(metrics, path / f"{prefix}_metrics.json")
    np.save(path / "test_predictions.npy", (scores >= threshold).astype(int))
    np.save(path / "test_scores.npy", scores)
    plot_diagnostics(
        split.labels, scores, threshold, path / f"{prefix}_diagnostics.png", f"{label}, seed {seed}"
    )
    return metrics


def _fit(model: str, cfg: AppConfig, splits: DataSplits, seed: int, path: Path) -> dict[str, float]:
    """Fit and save a model; returns model-specific details for the results table."""
    if model == "vqc":
        vqc = HybridVariationalClassifier(cfg.data.n_qubits, cfg.model)
        history = train_vqc(vqc, splits, cfg.training, seed)
        write_json(history, path / "training_history.json")
        torch.save(vqc.state_dict(), path / "vqc_weights.pt")
        return {"epochs": len(history["train_loss"])}
    if model == "svm":
        svm = build_classical_svm(cfg.model).fit(splits.train.features, splits.train.labels)
        joblib.dump(svm, path / "svm_model.pkl")
        return {}
    qsvm = QuantumKernelClassifier(cfg.data.n_qubits, cfg.model, _KERNEL_TYPES[model], seed)
    qsvm.fit(splits.train.features, splits.train.labels).save(path)
    assert qsvm.diagnostics is not None
    details = qsvm.diagnostics.to_dict()
    write_json(
        details
        | {
            "bandwidth": np.asarray(qsvm.kernel.bandwidth).tolist(),
            "alignment_history": qsvm.alignment_history,
        },
        path / "kernel_diagnostics.json",
    )
    return details


def _score(
    model: str, cfg: AppConfig, features: np.ndarray, seed: int, path: Path
) -> tuple[np.ndarray, float]:
    """Load a saved model and return test scores with their decision threshold."""
    if model == "vqc":
        vqc = HybridVariationalClassifier(cfg.data.n_qubits, cfg.model)
        weights = torch.load(path / "vqc_weights.pt", map_location="cpu", weights_only=True)
        vqc.load_state_dict(weights)
        return vqc.predict_proba(features), 0.5
    if model == "svm":
        return joblib.load(path / "svm_model.pkl").decision_function(features), 0.0
    qsvm = QuantumKernelClassifier(cfg.data.n_qubits, cfg.model, _KERNEL_TYPES[model], seed)
    return qsvm.load(path).decision_function(features), 0.0


def evaluate_run(model: str, cfg: AppConfig, seed: int) -> dict[str, float]:
    """Evaluate a saved run on its test split, using the configuration it was trained with."""
    model = validate_model_name(model)
    path = run_directory(cfg, model, seed)
    config_path = path / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"No trained '{model}' run for seed {seed} in {path}.")
    run_cfg = load_config(config_path)
    set_global_seed(seed)
    splits = prepare_data(run_cfg.data, seed)
    scores, threshold = _score(model, run_cfg, splits.test.features, seed, path)
    label = model_labels(run_cfg)[model]
    return _evaluate_scores(model, seed, splits.test, scores, threshold, path, label)


def train_run(model: str, cfg: AppConfig, seed: int) -> tuple[float, dict[str, float]]:
    """Train and save one model; returns the training time and model details."""
    model = validate_model_name(model)
    path = run_directory(cfg, model, seed)
    path.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)
    splits = prepare_data(cfg.data, seed)
    start = time.perf_counter()
    details = _fit(model, cfg, splits, seed, path)
    elapsed = time.perf_counter() - start
    save_config(cfg, path / "config.yaml")
    return elapsed, details


def run_experiment(model: str, cfg: AppConfig, seed: int) -> RunResult:
    """Train one model and evaluate it from its saved artifacts."""
    elapsed, details = train_run(model, cfg, seed)
    return RunResult(model, seed, evaluate_run(model, cfg, seed), elapsed, details)
