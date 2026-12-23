from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest

from qml_app.config import ModelConfig
from qml_app.data import DataConfig, prepare_data
from qml_app.kernels import (
    DegenerateKernelError,
    FidelityKernel,
    diagnose_kernel,
    effective_rank,
    haar_kernel,
    v1_kernel,
)
from qml_app.models import QuantumKernelClassifier
from qml_app.qnn_layers import zz_feature_map

RNG = np.random.default_rng(0)
X = RNG.normal(size=(6, 4))
Y = RNG.normal(size=(3, 4))


@pytest.mark.parametrize("kernel_type", ["zz", "angle"])
def test_kernel_is_symmetric_psd_with_unit_diagonal(kernel_type):
    kernel = FidelityKernel(kernel_type, 4, 2).matrix(X)
    np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(kernel), 1, atol=1e-12)
    assert np.linalg.eigvalsh(kernel).min() > -1e-10


def test_zz_kernel_matches_compute_uncompute_circuit():
    @qml.qnode(qml.device("default.qubit", wires=4))
    def circuit(a, b):
        zz_feature_map(a, 4, 2)
        qml.adjoint(zz_feature_map)(b, 4, 2)
        return qml.probs(wires=range(4))

    expected = [[circuit(a, b)[0] for b in Y] for a in X]
    np.testing.assert_allclose(FidelityKernel("zz", 4, 2).matrix(X, Y), expected, atol=1e-10)


def test_zz_kernel_matches_qiskit():
    library = pytest.importorskip("qiskit.circuit.library")
    from qiskit.quantum_info import Statevector

    template = library.zz_feature_map(4, reps=2, entanglement="full")

    def states(samples):
        return np.array([Statevector(template.assign_parameters(s)).data for s in samples])

    expected = abs(states(X) @ states(Y).conj().T) ** 2
    np.testing.assert_allclose(FidelityKernel("zz", 4, 2).matrix(X, Y), expected, atol=1e-10)


def test_angle_kernel_matches_closed_form():
    expected = np.prod(np.cos((X[:, None] - Y[None]) / 2) ** 2, axis=-1)
    np.testing.assert_allclose(FidelityKernel("angle", 4, 2).matrix(X, Y), expected, atol=1e-10)


def test_zz_kernel_is_about_ten_times_narrower_than_the_angle_kernel():
    """At small scales 1 - K grows quadratically; the pair terms enlarge its coefficient."""
    x = 1e-3 * RNG.normal(size=(40, 4))
    pairs = np.triu_indices(40, k=1)
    zz, angle = (1 - FidelityKernel(name, 4, 2).matrix(x)[pairs] for name in ("zz", "angle"))
    assert 8 < np.median(np.sqrt(zz / angle)) < 20


def test_finite_shots_converge_to_exact_kernel():
    sampled = FidelityKernel("zz", 4, 2, shots=200_000).matrix(X)
    exact = FidelityKernel("zz", 4, 2).matrix(X)
    np.testing.assert_array_equal(sampled, sampled.T)
    np.testing.assert_allclose(sampled, exact, atol=0.01)


def test_training_and_prediction_kernels_have_independent_shot_noise():
    x = RNG.normal(scale=0.3, size=(60, 4))
    exact = FidelityKernel("zz", 4, 2).matrix(x)
    kernel = FidelityKernel("zz", 4, 2, shots=16, seed=5)
    reloaded = FidelityKernel("zz", 4, 2, shots=16, seed=5)
    upper = np.triu_indices(60, k=1)
    training_noise = (kernel.matrix(x) - exact)[upper]
    prediction_noise = (reloaded.matrix(x, x) - exact)[upper]
    assert abs(np.corrcoef(training_noise, prediction_noise)[0, 1]) < 0.1


def test_adaptive_bandwidth_does_not_depend_on_feature_units():
    splits = prepare_data(DataConfig(n_samples=80), seed=3)
    x, y = splits.train.features, splits.train.labels
    small, large = FidelityKernel("adaptive", 4, 2), FidelityKernel("adaptive", 4, 2)
    history = small.fit_bandwidth(x, y, steps=5, learning_rate=0.05)
    np.testing.assert_allclose(large.fit_bandwidth(100 * x, y, 5, 0.05), history, atol=1e-6)
    np.testing.assert_allclose(100 * large.bandwidth, small.bandwidth, rtol=1e-6)


def test_constant_kernel_from_v1_is_rejected():
    model = QuantumKernelClassifier(4, ModelConfig())
    model.kernel.matrix = lambda x: np.full((len(x), len(x)), 1 / 16)
    with pytest.raises(DegenerateKernelError):
        model.fit(X, np.array([0, 1] * 3))


@pytest.mark.parametrize("shots", [None, 100])
def test_v1_kernel_is_constant_for_exact_and_measured_outcomes(shots):
    np.testing.assert_allclose(v1_kernel(X, shots), 1 / 16, atol=1e-12)


def test_diagnostics_of_extreme_kernels():
    labels = np.array([0, 1] * 30)
    haar = effective_rank(haar_kernel(60, 4))
    constant = diagnose_kernel(np.full((60, 60), 1 / 16), labels)
    assert constant.diagonal_error == pytest.approx(15 / 16)
    assert constant.effective_rank == pytest.approx(1 / 60)
    assert constant.verdict(haar) == "constant"
    identity = diagnose_kernel(np.eye(60), labels)
    assert identity.effective_rank == pytest.approx(1)
    assert identity.verdict(haar) == "near-identity"
    ideal = diagnose_kernel((labels[:, None] == labels[None]).astype(float), labels)
    assert ideal.target_alignment == pytest.approx(1)
    assert ideal.verdict(haar) == "healthy"


def test_mean_of_constant_kernel_equals_mean_fidelity_of_random_states():
    kernel = haar_kernel(400, 4)
    assert kernel[~np.eye(400, dtype=bool)].mean() == pytest.approx(1 / 16, abs=1e-3)
    np.testing.assert_allclose(np.diag(kernel), 1)


def test_adaptive_bandwidth_improves_alignment():
    splits = prepare_data(DataConfig(n_samples=80), seed=3)
    x, y = splits.train.features, splits.train.labels
    cfg = ModelConfig(alignment_steps=20)
    fixed = QuantumKernelClassifier(4, cfg, "zz").fit(x, y)
    adaptive = QuantumKernelClassifier(4, cfg, "adaptive").fit(x, y)
    assert adaptive.diagnostics.target_alignment > fixed.diagnostics.target_alignment
    assert adaptive.diagnostics.target_alignment == pytest.approx(max(adaptive.alignment_history))


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        QuantumKernelClassifier(4, ModelConfig()).decision_function(X)
