"""Fidelity quantum kernels, kernel diagnostics and kernel-target alignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from qml_app.config import KernelType
from qml_app.qnn_layers import angle_feature_map, build_state_circuit, zz_feature_map

# Starting points for the adaptive kernel, relative to the inverse RMS of the features.
# The best one is chosen on training data.
_BANDWIDTH_GRID = (0.03, 0.1, 0.3, 1.0)


class DegenerateKernelError(RuntimeError):
    """Raised when a kernel matrix carries no information about the data."""


@dataclass(frozen=True)
class KernelDiagnostics:
    """Summary of a symmetric training kernel matrix."""

    off_diagonal_mean: float
    off_diagonal_std: float
    target_alignment: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def centered_alignment(kernel: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Centered kernel-target alignment in [-1, 1] for labels in {-1, +1}."""
    centered = kernel - kernel.mean(0, keepdim=True) - kernel.mean(1, keepdim=True) + kernel.mean()
    y = labels - labels.mean()
    target = torch.outer(y, y)
    return (centered * target).sum() / (centered.norm() * target.norm() + 1e-12)


def diagnose_kernel(kernel: np.ndarray, labels: np.ndarray) -> KernelDiagnostics:
    """Describe a training kernel and reject one that is constant off the diagonal.

    A constant kernel gives every sample the same similarity to every other one,
    so an SVM can only predict a single class.
    """
    off_diagonal = kernel[~np.eye(len(kernel), dtype=bool)]
    if off_diagonal.std() < 1e-8:
        raise DegenerateKernelError(
            f"All off-diagonal kernel entries equal {off_diagonal.mean():.6g}. "
            "The kernel does not depend on the data; check the circuit measurement."
        )
    signed = torch.as_tensor(2.0 * labels - 1.0)
    return KernelDiagnostics(
        off_diagonal_mean=float(off_diagonal.mean()),
        off_diagonal_std=float(off_diagonal.std()),
        target_alignment=float(centered_alignment(torch.as_tensor(kernel), signed)),
    )


class FidelityKernel:
    """K(x, y) = |<phi(b * x)|phi(b * y)>|^2 with a per-qubit bandwidth vector b.

    Each statevector is simulated once, so an N x M matrix needs N + M circuit
    evaluations instead of N * M. With finite ``shots`` every entry is drawn from
    the binomial distribution of the all-zeros outcome of the compute-uncompute
    circuit, which is exactly what a noiseless device would return. Training matrices
    and prediction matrices draw from separate random streams.
    """

    def __init__(
        self,
        kernel_type: KernelType,
        n_qubits: int,
        layers: int,
        bandwidth: float | np.ndarray = 1.0,
        shots: int | None = None,
        seed: int = 0,
    ) -> None:
        feature_map = angle_feature_map if kernel_type == "angle" else zz_feature_map
        self._state = build_state_circuit(feature_map, n_qubits, layers)
        self.bandwidth = np.broadcast_to(np.asarray(bandwidth, dtype=np.float64), (n_qubits,))
        self.shots = shots
        self._training_rng, self._prediction_rng = np.random.default_rng(seed).spawn(2)

    def _fidelity(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        states_a = self._state(a)
        states_b = states_a if b is None else self._state(b)
        return (states_a @ states_b.conj().T).abs() ** 2

    def matrix(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """Kernel matrix between ``a`` and ``b``; symmetric when ``b`` is omitted."""
        tensor_a = torch.as_tensor(a * self.bandwidth)
        tensor_b = None if b is None else torch.as_tensor(b * self.bandwidth)
        with torch.no_grad():
            kernel = self._fidelity(tensor_a, tensor_b).numpy().clip(0.0, 1.0)
        if self.shots is None:
            return kernel
        if b is not None:
            return self._prediction_rng.binomial(self.shots, kernel) / self.shots
        upper = np.triu(self._training_rng.binomial(self.shots, kernel) / self.shots, k=1)
        return upper + upper.T + np.eye(len(upper))

    def fit_bandwidth(
        self, x: np.ndarray, y: np.ndarray, steps: int, learning_rate: float
    ) -> list[float]:
        """Maximise centered kernel-target alignment over the bandwidths.

        Uses training data only. Returns the alignment before each step, followed
        by the alignment of the bandwidths that are kept.
        """
        inputs = torch.as_tensor(x)
        labels = torch.as_tensor(2.0 * y - 1.0)

        def alignment(log_bandwidth: torch.Tensor) -> torch.Tensor:
            return centered_alignment(self._fidelity(inputs * log_bandwidth.exp()), labels)

        n_qubits = len(self.bandwidth)
        rms = np.sqrt((x**2).mean())
        starts = [
            torch.full((n_qubits,), float(np.log(b / rms)), dtype=inputs.dtype)
            for b in _BANDWIDTH_GRID
        ]
        with torch.no_grad():
            start = max(starts, key=lambda s: alignment(s).item())

        parameter = start.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=learning_rate)
        best_value, best_parameter = -np.inf, start
        history = []
        for step in range(steps + 1):
            value = alignment(parameter)
            if value.item() > best_value:
                best_value, best_parameter = value.item(), parameter.detach().clone()
            if step == steps:
                break
            history.append(value.item())
            optimizer.zero_grad()
            (-value).backward()
            optimizer.step()

        self.bandwidth = best_parameter.exp().numpy()
        return [*history, best_value]
