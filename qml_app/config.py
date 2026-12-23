"""Typed, validated experiment configuration.

The defaults reproduce Section 3 of the accompanying paper
(https://doi.org/10.5281/zenodo.17644225). Values the paper does not state are
listed in ``docs/paper_alignment.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DatasetName = Literal["moons", "circles", "breast_cancer"]
KernelType = Literal["zz", "angle", "adaptive"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_choice(name: str, value: object, choices: tuple[str, ...]) -> None:
    _require(value in choices, f"{name} must be one of {choices}, got {value!r}.")


@dataclass
class DataConfig:
    dataset: DatasetName = "moons"
    n_samples: int = 300
    noise: float = 0.25
    test_size: float = 0.20
    val_size: float = 0.10
    # None: the run seed also controls data generation and splitting (paper, Sec. 4.1).
    # An integer freezes the data so that only model initialisation varies.
    random_state: int | None = None
    feature_scaler: Literal["standard", "minmax", "robust"] = "standard"
    feature_expansion: Literal["polynomial", "none"] = "polynomial"
    expansion_degree: int = 3
    n_qubits: int = 4
    # None keeps the PCA outputs as they are (paper). A number multiplies all features by one
    # factor, so that their RMS over the training split equals that number.
    feature_scale: float | None = None
    # Further independent test samples; synthetic datasets only.
    extra_test_samples: int = 0
    # breast_cancer only: all rows, or one of two disjoint parts of them.
    pool: Literal["all", "tuning", "evaluation"] = "all"

    def __post_init__(self) -> None:
        _require_choice("data.dataset", self.dataset, ("moons", "circles", "breast_cancer"))
        _require_choice(
            "data.feature_scaler", self.feature_scaler, ("standard", "minmax", "robust")
        )
        _require_choice("data.feature_expansion", self.feature_expansion, ("polynomial", "none"))
        _require(self.n_samples >= 20, "data.n_samples must be at least 20.")
        _require(self.noise >= 0, "data.noise must be non-negative.")
        _require(self.test_size > 0 and self.val_size > 0, "Split sizes must be positive.")
        _require(self.test_size + self.val_size < 1, "test_size + val_size must be below 1.")
        _require(self.expansion_degree >= 1, "data.expansion_degree must be at least 1.")
        _require(self.n_qubits >= 2, "data.n_qubits must be at least 2.")
        _require_choice("data.pool", self.pool, ("all", "tuning", "evaluation"))
        _require(
            self.feature_scale is None or self.feature_scale > 0,
            "data.feature_scale must be null or positive.",
        )
        _require(self.extra_test_samples >= 0, "data.extra_test_samples must not be negative.")
        _require(
            self.dataset != "breast_cancer" or self.extra_test_samples == 0,
            "data.extra_test_samples needs a synthetic dataset.",
        )


@dataclass
class ModelConfig:
    shots: int | None = None  # quantum kernels only
    feature_layers: int = 2
    # Hybrid VQC
    vqc_encoding: Literal["rotation", "ising"] = "rotation"
    variational_layers: int = 3
    hidden_dim: int = 64  # 0: linear readout
    activation: Literal["relu", "silu"] = "relu"
    dropout: float = 0.15
    # Support vector machines and logistic regression
    kernel_type: KernelType = "zz"
    regularization: float = 1.0
    svm_gamma: float | Literal["scale"] = "scale"
    alignment_steps: int = 100
    alignment_learning_rate: float = 0.05

    def __post_init__(self) -> None:
        _require_choice("model.vqc_encoding", self.vqc_encoding, ("rotation", "ising"))
        _require_choice("model.activation", self.activation, ("relu", "silu"))
        _require_choice("model.kernel_type", self.kernel_type, ("zz", "angle", "adaptive"))
        _require(self.shots is None or self.shots > 0, "model.shots must be null or positive.")
        _require(self.feature_layers >= 1, "model.feature_layers must be at least 1.")
        _require(self.variational_layers >= 1, "model.variational_layers must be at least 1.")
        _require(self.hidden_dim >= 0, "model.hidden_dim must not be negative.")
        _require(0 <= self.dropout < 1, "model.dropout must be in [0, 1).")
        _require(self.regularization > 0, "model.regularization must be positive.")
        _require(
            self.svm_gamma == "scale" or float(self.svm_gamma) > 0,
            "model.svm_gamma must be 'scale' or positive.",
        )
        _require(self.alignment_steps >= 0, "model.alignment_steps must be non-negative.")
        _require(self.alignment_learning_rate > 0, "alignment_learning_rate must be positive.")


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 16
    optimizer: Literal["adam", "adamw"] = "adam"
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    gradient_clip: float | None = 1.0
    patience: int = 10
    min_delta: float = 0.001
    checkpoint_metric: Literal["val_accuracy", "val_loss"] = "val_accuracy"
    lr_scheduler: Literal["none", "plateau"] = "none"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    log_interval: int = 10

    def __post_init__(self) -> None:
        _require_choice(
            "training.checkpoint_metric", self.checkpoint_metric, ("val_accuracy", "val_loss")
        )
        _require_choice("training.optimizer", self.optimizer, ("adam", "adamw"))
        _require_choice("training.lr_scheduler", self.lr_scheduler, ("none", "plateau"))
        _require_choice("training.device", self.device, ("auto", "cpu", "cuda", "mps"))
        _require(self.epochs >= 1, "training.epochs must be at least 1.")
        _require(self.batch_size >= 1, "training.batch_size must be at least 1.")
        _require(self.learning_rate > 0, "training.learning_rate must be positive.")
        _require(self.weight_decay >= 0, "training.weight_decay must be non-negative.")
        _require(self.patience >= 1, "training.patience must be at least 1.")
        _require(self.log_interval >= 1, "training.log_interval must be at least 1.")


@dataclass
class EvaluationConfig:
    save_path: str = "artifacts"


@dataclass
class BenchmarkConfig:
    seeds: list[int] = field(default_factory=lambda: [1001, 1002, 1003, 1004, 1005, 1006])
    models: list[str] = field(
        default_factory=lambda: ["vqc", "kernel", "kernel-angle", "kernel-adaptive", "svm"]
    )

    def __post_init__(self) -> None:
        _require(len(self.seeds) > 0, "benchmark.seeds must not be empty.")
        _require(len(set(self.seeds)) == len(self.seeds), "benchmark.seeds must be unique.")
        _require(len(self.models) > 0, "benchmark.models must not be empty.")


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
