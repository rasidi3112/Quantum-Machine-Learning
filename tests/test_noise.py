from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qml_app.config import ModelConfig
from qml_app.kernels import FidelityKernel
from qml_app.models import HybridVariationalClassifier
from qml_app.noise import noisy_kernels, noisy_outcome_probabilities, scores_from_outcomes
from qml_app.qnn_layers import FEATURE_MAPS

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(5, 4)), RNG.normal(size=(3, 4))


@pytest.mark.parametrize("kernel_type", ["zz", "angle"])
def test_noiseless_density_matrices_reproduce_the_statevector_kernel(kernel_type):
    kernel = FidelityKernel(kernel_type, 4, 2, bandwidth=0.3)
    train, test = noisy_kernels(kernel, X, Y, p=0.0)
    np.testing.assert_allclose(train, kernel.matrix(X), atol=1e-12)
    np.testing.assert_allclose(test, kernel.matrix(Y, X), atol=1e-12)


@pytest.mark.parametrize("kernel_type", ["zz", "angle"])
def test_noisy_kernel_matches_the_compute_uncompute_circuit(kernel_type):
    feature_map, p = FEATURE_MAPS[kernel_type], 0.02

    @qml.qnode(qml.device("default.mixed", wires=4))
    def circuit(x, y):
        feature_map(x, 4, 2)
        qml.adjoint(feature_map)(y, 4, 2)
        return qml.probs(wires=range(4))

    noisy = qml.noise.insert(circuit, qml.DepolarizingChannel, p, position="all")
    train, test = noisy_kernels(FidelityKernel(kernel_type, 4, 2), X, Y, p)
    np.testing.assert_allclose(test, [[noisy(y, x)[0] for x in X] for y in Y], atol=1e-12)
    np.testing.assert_allclose(train[0, 1:], [noisy(X[0], x)[0] for x in X[1:]], atol=1e-12)
    np.testing.assert_array_equal(np.diag(train), 1)


@pytest.mark.parametrize("encoding", ["rotation", "ising"])
def test_vqc_scores_from_outcomes(encoding):
    cfg = ModelConfig(vqc_encoding=encoding)
    model = HybridVariationalClassifier(4, cfg)
    exact = model.decision_function(X)
    probabilities = noisy_outcome_probabilities(model, X, cfg, p=0.0)
    np.testing.assert_allclose(
        scores_from_outcomes(model, probabilities, None, RNG), exact, atol=1e-5
    )
    sampled = scores_from_outcomes(model, probabilities, 1_000_000, RNG)
    np.testing.assert_allclose(sampled, exact, atol=0.02)


def test_strong_noise_removes_the_data():
    cfg = ModelConfig()
    model = HybridVariationalClassifier(4, cfg)
    probabilities = noisy_outcome_probabilities(model, X, cfg, p=0.75)
    np.testing.assert_allclose(probabilities, 1 / 16, atol=1e-6)
