"""Density-matrix simulation of the circuits under depolarizing gate noise.

After every gate, a depolarizing channel of probability p acts on each qubit the gate touched.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pennylane as qml
import torch

from qml_app.config import ModelConfig
from qml_app.kernels import FidelityKernel, mirror_pairs
from qml_app.models import HybridVariationalClassifier
from qml_app.qnn_layers import FEATURE_MAPS, vqc_ansatz


def _density_matrices(
    circuit: Callable[[], None], n_qubits: int, p: float, before: bool = False
) -> np.ndarray:
    @qml.qnode(qml.device("default.mixed", wires=n_qubits))
    def state():
        circuit()
        return qml.density_matrix(wires=range(n_qubits))

    if p > 0:
        state = qml.noise.insert(state, qml.DepolarizingChannel, p, position="all", before=before)
    return np.asarray(state())


def noisy_kernels(
    kernel: FidelityKernel, train: np.ndarray, test: np.ndarray, p: float
) -> tuple[np.ndarray, np.ndarray]:
    """Training and test kernel of the noisy compute-uncompute circuit, without shot noise.

    P(0...0) of the circuit U(y)^dagger U(x) equals Tr[rho(x) E(y)]. Here rho(x) is the noisy
    encoding of x, and E(y) is |0><0| propagated backwards through the noisy inverse circuit,
    which is the encoding of y with the noise placed before each gate. N + M simulations
    therefore give the exact N x M matrix.
    """
    n_qubits = len(kernel.bandwidth)

    def encode(x: np.ndarray, before: bool) -> np.ndarray:
        angles = x * kernel.bandwidth
        feature_map = FEATURE_MAPS[kernel.kernel_type]
        states = _density_matrices(
            lambda: feature_map(angles, n_qubits, kernel.layers), n_qubits, p, before
        )
        return states.reshape(len(x), -1)

    effects = encode(train, before=True).conj().T
    train_kernel, test_kernel = (
        (encode(x, before=False) @ effects).real.clip(0, 1) for x in (train, test)
    )
    return mirror_pairs(train_kernel), test_kernel


def noisy_outcome_probabilities(
    model: HybridVariationalClassifier, features: np.ndarray, cfg: ModelConfig, p: float
) -> np.ndarray:
    """Probabilities of the 2^n measurement outcomes of the VQC circuit for each row."""
    weights = model.embedding.weights.detach().double().numpy()
    n_qubits = features.shape[1]
    states = _density_matrices(
        lambda: vqc_ansatz(features, weights, cfg.vqc_encoding, n_qubits, cfg.feature_layers),
        n_qubits,
        p,
    )
    return np.einsum("nii->ni", states).real.clip(0, 1)


def scores_from_outcomes(
    model: HybridVariationalClassifier,
    probabilities: np.ndarray,
    shots: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Logits of the classical readout for exact or sampled expectation values <Z_i>."""
    if shots is not None:
        normalized = probabilities / probabilities.sum(axis=1, keepdims=True)
        probabilities = rng.multinomial(shots, normalized) / shots
    n_qubits = int(np.log2(probabilities.shape[1]))
    bits = (np.arange(2**n_qubits)[:, None] >> np.arange(n_qubits)[::-1]) & 1
    expectations = torch.as_tensor(probabilities @ (1 - 2 * bits), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model.readout(expectations).squeeze(-1).numpy()
