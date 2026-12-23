"""The hybrid VQC with its ablations, the quantum kernel SVM and the classical baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

import joblib
import numpy as np
import pennylane as qml
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torch import nn

from qml_app.config import KernelType, ModelConfig
from qml_app.kernels import (
    DegenerateKernelError,
    FidelityKernel,
    KernelDiagnostics,
    diagnose_kernel,
)
from qml_app.qnn_layers import build_variational_circuit

_ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}

Embedding = Literal["quantum", "frozen", "classical", "none"]


class Classifier(Protocol):
    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """One score per row; scores >= 0 predict class 1."""


def _build_embedding(kind: Embedding, n_qubits: int, cfg: ModelConfig) -> nn.Module:
    if kind == "none":
        return nn.Identity()
    if kind == "classical":
        return nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh(),
            nn.Linear(n_qubits, n_qubits, bias=False),
            nn.Tanh(),
        )
    circuit, weight_shapes = build_variational_circuit(
        cfg.vqc_encoding, n_qubits, cfg.feature_layers, cfg.variational_layers, cfg.shots
    )
    return qml.qnn.TorchLayer(circuit, weight_shapes).requires_grad_(kind == "quantum")


class HybridVariationalClassifier(nn.Module):
    """An embedding with one output per qubit, followed by a small classical readout.

    ``embedding`` is the trained quantum circuit of the VQC or one of its ablations: the same
    circuit frozen at its random initial weights, a classical layer with the same number of
    parameters (36 for 4 qubits and 3 layers) and output range, or no embedding, which leaves
    a plain MLP. ``forward`` returns logits; the sigmoid of the paper is part of the loss.
    """

    def __init__(self, n_qubits: int, cfg: ModelConfig, embedding: Embedding = "quantum") -> None:
        super().__init__()
        self.embedding = _build_embedding(embedding, n_qubits, cfg)
        if cfg.hidden_dim == 0:
            self.readout: nn.Module = nn.Linear(n_qubits, 1)
        else:
            self.readout = nn.Sequential(
                nn.Linear(n_qubits, cfg.hidden_dim),
                _ACTIVATIONS[cfg.activation](),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.embedding(x).to(x.dtype)).squeeze(-1)

    @torch.no_grad()
    def decision_function(self, features: np.ndarray) -> np.ndarray:
        """Logit of class 1 per row. Unlike probabilities, logits do not saturate at 1."""
        self.eval()
        device = next(self.parameters()).device
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        return self(x).cpu().numpy()


class QuantumKernelClassifier:
    """SVM on a precomputed fidelity quantum kernel."""

    def __init__(
        self, n_qubits: int, cfg: ModelConfig, kernel_type: KernelType | None = None, seed: int = 0
    ) -> None:
        self.cfg = cfg
        self.kernel_type = kernel_type or cfg.kernel_type
        self.kernel = FidelityKernel(
            self.kernel_type, n_qubits, cfg.feature_layers, shots=cfg.shots, seed=seed
        )
        self.alignment_history: list[float] = []
        self.diagnostics: KernelDiagnostics | None = None
        self._svc: SVC | None = None
        self._train_features: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> QuantumKernelClassifier:
        if self.kernel_type == "adaptive":
            self.alignment_history = self.kernel.fit_bandwidth(
                features, labels, self.cfg.alignment_steps, self.cfg.alignment_learning_rate
            )
        train_kernel = self.kernel.matrix(features)
        self.diagnostics = diagnose_kernel(train_kernel, labels)
        if self.diagnostics.off_diagonal_std < 1e-6:
            raise DegenerateKernelError(
                f"All off-diagonal kernel entries equal {self.diagnostics.off_diagonal_mean:.6g}. "
                "The kernel does not depend on the data; check the circuit measurement."
            )
        self._svc = SVC(kernel="precomputed", C=self.cfg.regularization).fit(train_kernel, labels)
        self._train_features = features
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        if self._svc is None or self._train_features is None:
            raise RuntimeError("The model must be fitted or loaded before prediction.")
        return self._svc.decision_function(self.kernel.matrix(features, self._train_features))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"svc": self._svc, "bandwidth": np.asarray(self.kernel.bandwidth)},
            path / "kernel_model_params.pkl",
        )
        np.save(path / "train_features.npy", self._train_features)

    def load(self, path: Path) -> QuantumKernelClassifier:
        """Restore a fitted model. Only load files you trust: they are pickles."""
        state = joblib.load(path / "kernel_model_params.pkl")
        self._svc = state["svc"]
        self.kernel.bandwidth = state["bandwidth"]
        self._train_features = np.load(path / "train_features.npy")
        return self


def build_classical_svm(cfg: ModelConfig) -> SVC:
    """RBF-kernel SVM baseline (paper, Sec. 4.1)."""
    return SVC(kernel="rbf", C=cfg.regularization, gamma=cfg.svm_gamma)


def build_logistic_regression(cfg: ModelConfig) -> LogisticRegression:
    return LogisticRegression(C=cfg.regularization, max_iter=10_000)
