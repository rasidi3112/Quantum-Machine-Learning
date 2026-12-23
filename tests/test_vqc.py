from __future__ import annotations

import numpy as np
import pennylane as qml
import pytest
import torch

from qml_app.config import ModelConfig, TrainingConfig
from qml_app.data import DataConfig, prepare_data
from qml_app.models import HybridVariationalClassifier
from qml_app.qnn_layers import vqc_ansatz
from qml_app.training import train_network
from qml_app.utils.seed import set_global_seed

EMBEDDINGS = ("quantum", "frozen", "classical", "none")


def test_architecture_matches_paper():
    model = HybridVariationalClassifier(4, ModelConfig())
    assert model.embedding.weights.shape == (3, 4, 3)
    assert (model.readout[0].in_features, model.readout[0].out_features) == (4, 64)
    assert isinstance(model.readout[1], torch.nn.ReLU)
    assert (model.readout[3].in_features, model.readout[3].out_features) == (64, 1)


@pytest.mark.parametrize("encoding", ["rotation", "ising"])
def test_batched_forward_matches_single_samples(encoding):
    model = HybridVariationalClassifier(4, ModelConfig(vqc_encoding=encoding)).eval()
    x = torch.randn(5, 4)
    torch.testing.assert_close(model(x), torch.cat([model(row[None]) for row in x]))


def test_confident_scores_stay_distinct():
    model = HybridVariationalClassifier(4, ModelConfig())
    with torch.no_grad():
        model.readout[-1].weight.mul_(1000)
        model.readout[-1].bias.fill_(50)
    scores = model.decision_function(np.random.default_rng(0).normal(size=(50, 4)))
    assert len(np.unique(scores)) == 50


def pennylane_vqc(encoding: str):
    """The VQC circuit simulated gate by gate, as reference for ``CircuitLayers``."""

    @qml.qnode(qml.device("default.qubit", wires=4), interface="torch", diff_method="backprop")
    def circuit(x, weights):
        vqc_ansatz(x, weights, encoding, 4, 2)
        return [qml.expval(qml.PauliZ(wire)) for wire in range(4)]

    return lambda x, weights: torch.stack(circuit(x, weights), dim=-1)


@pytest.mark.parametrize("encoding", ["rotation", "ising"])
def test_circuit_and_gradients_match_pennylane(encoding):
    model = HybridVariationalClassifier(4, ModelConfig(vqc_encoding=encoding))
    x, probe = torch.randn(6, 4), torch.randn(6, 4)
    outputs = model.embedding(model.fixed_part(x))
    (gradient,) = torch.autograd.grad((outputs * probe).sum(), model.embedding.weights)
    weights = model.embedding.weights.detach().double().requires_grad_(True)
    expected = pennylane_vqc(encoding)(x.double(), weights)
    torch.testing.assert_close(outputs, expected.float(), atol=1e-5, rtol=0)
    (expected_gradient,) = torch.autograd.grad((expected * probe).sum(), weights)
    torch.testing.assert_close(gradient, expected_gradient.float(), atol=1e-5, rtol=0)


def test_training_reduces_loss_and_is_deterministic():
    splits = prepare_data(DataConfig(n_samples=80), seed=1)
    cfg = TrainingConfig(epochs=4, learning_rate=0.02, device="cpu")

    def run():
        set_global_seed(1)
        return train_network(HybridVariationalClassifier(4, ModelConfig()), splits, cfg, seed=1)

    first, second = run(), run()
    assert first == second
    assert first["train_loss"][-1] < first["train_loss"][0]


def test_ablations_share_the_readout_and_match_in_size():
    models = {e: HybridVariationalClassifier(4, ModelConfig(), e) for e in EMBEDDINGS}
    trainable = {
        e: sum(p.numel() for p in m.embedding.parameters() if p.requires_grad)
        for e, m in models.items()
    }
    assert trainable == {"quantum": 36, "frozen": 0, "classical": 36, "none": 0}
    assert len({sum(p.numel() for p in m.readout.parameters()) for m in models.values()}) == 1
    outputs = models["classical"].embedding(100 * torch.randn(20, 4))
    assert outputs.abs().max() <= 1


def test_frozen_circuit_starts_like_the_vqc_and_stays_fixed():
    splits = prepare_data(DataConfig(n_samples=80, feature_scale=0.3), seed=1)
    weights = {}
    for embedding in ("quantum", "frozen"):
        set_global_seed(1)
        model = HybridVariationalClassifier(4, ModelConfig(), embedding)
        before = model.embedding.weights.detach().clone()
        train_network(model, splits, TrainingConfig(epochs=2, device="cpu"), seed=1)
        weights[embedding] = (before, model.embedding.weights.detach())
    torch.testing.assert_close(weights["quantum"][0], weights["frozen"][0])
    torch.testing.assert_close(*weights["frozen"], rtol=0, atol=0)
    assert not torch.allclose(*weights["quantum"])


@pytest.mark.parametrize("embedding", EMBEDDINGS)
def test_history_describes_the_whole_model(embedding):
    """Fixed embeddings are evaluated once before training; the result must not differ."""
    splits = prepare_data(DataConfig(n_samples=80, feature_scale=0.3), seed=1)
    set_global_seed(1)
    model = HybridVariationalClassifier(4, ModelConfig(), embedding)
    history = train_network(model, splits, TrainingConfig(epochs=3, device="cpu"), seed=1)
    logits = torch.as_tensor(model.decision_function(splits.val.features))
    labels = torch.as_tensor(splits.val.labels, dtype=torch.float32)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).item()
    assert min(abs(loss - value) for value in history["val_loss"]) < 1e-5


def test_finite_shots_are_rejected():
    with pytest.raises(ValueError, match="kernels"):
        HybridVariationalClassifier(4, ModelConfig(shots=100))


def test_linear_readout_has_no_hidden_layer():
    model = HybridVariationalClassifier(4, ModelConfig(hidden_dim=0))
    assert isinstance(model.readout, torch.nn.Linear)
    assert model(torch.randn(5, 4)).shape == (5,)
