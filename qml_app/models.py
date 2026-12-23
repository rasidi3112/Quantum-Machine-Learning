"""The hybrid VQC, the quantum kernel SVM and the classical SVM baseline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pennylane as qml
import torch
from sklearn.svm import SVC
from torch import nn

from qml_app.config import KernelType, ModelConfig
from qml_app.kernels import FidelityKernel, KernelDiagnostics, diagnose_kernel
from qml_app.qnn_layers import build_variational_circuit

_ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


class HybridVariationalClassifier(nn.Module):
    """Variational circuit followed by a small classical network.

    ``forward`` returns logits. The sigmoid of the paper is applied in
    ``predict_proba`` and, for numerical stability, inside the training loss.
    """

    def __init__(self, n_qubits: int, cfg: ModelConfig) -> None:
        super().__init__()
        circuit, weight_shapes = build_variational_circuit(
            cfg.vqc_encoding, n_qubits, cfg.feature_layers, cfg.variational_layers, cfg.shots
        )
        self.quantum_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        self.post_net = nn.Sequential(
            nn.Linear(n_qubits, cfg.hidden_dim),
            _ACTIVATIONS[cfg.activation](),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expectations = self.quantum_layer(x).to(x.dtype)
        return self.post_net(expectations).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Probability of class 1 for each row of ``features``."""
        self.eval()
        device = next(self.parameters()).device
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        return torch.sigmoid(self(x)).cpu().numpy()


class QuantumKernelClassifier:
    """SVM on a precomputed fidelity quantum kernel."""

    def __init__(
        self, n_qubits: int, cfg: ModelConfig, kernel_type: KernelType | None = None, seed: int = 0
    ) -> None:
        self.cfg = cfg
        self.n_qubits = n_qubits
        self.kernel_type = kernel_type or cfg.kernel_type
        self.kernel = FidelityKernel(
            self.kernel_type, n_qubits, cfg.feature_layers, cfg.kernel_bandwidth, cfg.shots, seed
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
        self._svc = SVC(kernel="precomputed", C=self.cfg.kernel_regularization)
        self._svc.fit(train_kernel, labels)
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
    """RBF-kernel SVM baseline with the same C as the quantum kernel (paper, Sec. 4.1)."""
    return SVC(kernel="rbf", C=cfg.kernel_regularization)
