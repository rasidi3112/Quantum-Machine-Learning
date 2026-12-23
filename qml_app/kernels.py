"""Fidelity quantum kernels, kernel diagnostics and kernel-target alignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Literal

import numpy as np
import torch

from qml_app.config import KernelType
from qml_app.qnn_layers import FEATURE_MAPS, build_state_circuit

# Starting points for the adaptive kernel, relative to the inverse RMS of the features.
# The best one is chosen on training data.
_BANDWIDTH_GRID = (0.03, 0.1, 0.3, 1.0)

Verdict = Literal["constant", "near-identity", "healthy"]


class DegenerateKernelError(RuntimeError):
    """Raised when a kernel matrix carries no information about the data."""


@dataclass(frozen=True)
class KernelDiagnostics:
    """Summary of a symmetric training kernel matrix; only the alignment uses labels."""

    diagonal_error: float  # largest |K(x, x) - 1|; a noiseless fidelity kernel has 0
    off_diagonal_mean: float
    off_diagonal_std: float
    effective_rank: float  # exp(entropy of the normalized spectrum) / n: 1/n for a constant
    target_alignment: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def verdict(self, haar_effective_rank: float) -> Verdict:
        """Classify the kernel before any SVM is trained.

        ``haar_effective_rank`` is the effective rank of the same number of random states
        (:func:`haar_kernel`), the limit in which the encoding has lost all structure.
        """
        if self.off_diagonal_std < 1e-6 < self.off_diagonal_mean:
            return "constant"
        if self.effective_rank > 0.5 * haar_effective_rank:
            return "near-identity"
        return "healthy"


def centered_alignment(kernel: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Centered kernel-target alignment in [-1, 1] for labels in {-1, +1}."""
    centered = kernel - kernel.mean(0, keepdim=True) - kernel.mean(1, keepdim=True) + kernel.mean()
    y = labels - labels.mean()
    target = torch.outer(y, y)
    return (centered * target).sum() / (centered.norm() * target.norm() + 1e-12)


def effective_rank(kernel: np.ndarray) -> float:
    eigenvalues = np.linalg.eigvalsh(kernel).clip(min=0)
    weights = eigenvalues[eigenvalues > 1e-12 * eigenvalues.sum()] / eigenvalues.sum()
    return float(np.exp(-(weights * np.log(weights)).sum()) / len(kernel))


def diagnose_kernel(kernel: np.ndarray, labels: np.ndarray) -> KernelDiagnostics:
    off_diagonal = kernel[~np.eye(len(kernel), dtype=bool)]
    signed = torch.as_tensor(2.0 * labels - 1.0)
    return KernelDiagnostics(
        diagonal_error=float(np.abs(np.diag(kernel) - 1).max()),
        off_diagonal_mean=float(off_diagonal.mean()),
        off_diagonal_std=float(off_diagonal.std()),
        effective_rank=effective_rank(kernel),
        target_alignment=float(centered_alignment(torch.as_tensor(kernel), signed)),
    )


def haar_kernel(n_samples: int, n_qubits: int, seed: int = 0) -> np.ndarray:
    """Fidelity kernel of Haar-random states, the reference for a structureless encoding."""
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(n_samples, 2**n_qubits, 2)) @ np.array([1, 1j])
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    return np.abs(states @ states.conj().T) ** 2


def sample_kernel(kernel: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Finite-shot estimate: every entry is a binomial frequency of the all-zeros outcome."""
    return rng.binomial(shots, kernel) / shots


def mirror_pairs(kernel: np.ndarray) -> np.ndarray:
    """Symmetric matrix from the measured pairs i < j; the diagonal is known to be 1."""
    upper = np.triu(kernel, k=1)
    return upper + upper.T + np.eye(len(upper))


def v1_kernel(x: np.ndarray, shots: int | None = None, seed: int = 0) -> np.ndarray:
    """Training kernel as release 1.0.0 computed it: the mean over all outcomes.

    The circuit is RY(x) followed by RY(y)^dagger. The probabilities of the 2^n outcomes, exact
    or measured, sum to one, so their mean is 2^-n for every pair. The fidelity is the
    probability of the all-zeros outcome alone.
    """
    half_angles = (x[:, None] - x[None]) / 2
    ones = np.sin(half_angles) ** 2  # probability that each qubit is measured as 1
    bits = np.array(list(product((0, 1), repeat=x.shape[1])))
    outcomes = np.where(bits, ones[..., None, :], 1 - ones[..., None, :]).prod(axis=-1)
    if shots is not None:
        outcomes /= outcomes.sum(axis=-1, keepdims=True)
        outcomes = np.random.default_rng(seed).multinomial(shots, outcomes) / shots
    return outcomes.mean(axis=-1)


class FidelityKernel:
    """K(x, y) = |<phi(b * x)|phi(b * y)>|^2 with a per-qubit bandwidth vector b.

    Each statevector is simulated once, so an N x M matrix needs N + M circuit
    evaluations instead of N * M. With finite ``shots``, training matrices and
    prediction matrices draw from separate random streams.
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
        self.kernel_type = kernel_type
        self.layers = layers
        self._state = build_state_circuit(FEATURE_MAPS[kernel_type], n_qubits, layers)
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
        if b is None:
            return mirror_pairs(sample_kernel(kernel, self.shots, self._training_rng))
        return sample_kernel(kernel, self.shots, self._prediction_rng)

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
