from __future__ import annotations

import numpy as np
import pytest
import torch

from qml_app.config import ModelConfig, TrainingConfig
from qml_app.data import DataConfig, prepare_data
from qml_app.models import HybridVariationalClassifier
from qml_app.training import train_vqc
from qml_app.utils.seed import set_global_seed


def test_architecture_matches_paper():
    model = HybridVariationalClassifier(4, ModelConfig())
    assert model.quantum_layer.weights.shape == (3, 4, 3)
    assert (model.post_net[0].in_features, model.post_net[0].out_features) == (4, 64)
    assert isinstance(model.post_net[1], torch.nn.ReLU)
    assert (model.post_net[3].in_features, model.post_net[3].out_features) == (64, 1)


@pytest.mark.parametrize("encoding", ["rotation", "ising"])
def test_batched_forward_matches_single_samples(encoding):
    model = HybridVariationalClassifier(4, ModelConfig(vqc_encoding=encoding)).eval()
    x = torch.randn(5, 4)
    torch.testing.assert_close(model(x), torch.cat([model(row[None]) for row in x]))


def test_confident_scores_stay_distinct():
    model = HybridVariationalClassifier(4, ModelConfig())
    with torch.no_grad():
        model.post_net[-1].weight.mul_(1000)
        model.post_net[-1].bias.fill_(50)
    scores = model.decision_function(np.random.default_rng(0).normal(size=(50, 4)))
    assert len(np.unique(scores)) == 50


@pytest.mark.parametrize("shots", [None, 100])
def test_gradients_reach_quantum_weights(shots):
    model = HybridVariationalClassifier(4, ModelConfig(shots=shots, variational_layers=1))
    model(torch.randn(3, 4)).sum().backward()
    assert model.quantum_layer.weights.grad.abs().sum() > 0


def test_training_reduces_loss_and_is_deterministic():
    splits = prepare_data(DataConfig(n_samples=80), seed=1)
    cfg = TrainingConfig(epochs=4, learning_rate=0.02, device="cpu")

    def run():
        set_global_seed(1)
        return train_vqc(HybridVariationalClassifier(4, ModelConfig()), splits, cfg, seed=1)

    first, second = run(), run()
    assert first == second
    assert first["train_loss"][-1] < first["train_loss"][0]
