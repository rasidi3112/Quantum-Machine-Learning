"""Show why the QSVM of release 1.0.0 always scored 50% accuracy.

The v1 circuit returned the probabilities of all 2**n outcomes and the model
averaged them. Probabilities sum to one, so every kernel entry became 1 / 2**n
regardless of the data. The fidelity is the probability of outcome |0...0> alone.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from qml_app.config import DataConfig
from qml_app.data import prepare_data

N_QUBITS = 4


@qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
def compute_uncompute(x, y):
    """The v1 circuit without its fixed Ising gates, which cancel exactly."""
    for wire in range(N_QUBITS):
        qml.RY(x[..., wire], wires=wire)
    for wire in range(N_QUBITS):
        qml.RY(-y[..., wire], wires=wire)
    return qml.probs(wires=range(N_QUBITS))


def outcome_probabilities(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    left = np.repeat(a, len(b), axis=0)
    right = np.tile(b, (len(a), 1))
    return np.asarray(compute_uncompute(left, right)).reshape(len(a), len(b), -1)


def average_all_outcomes(probabilities: np.ndarray) -> np.ndarray:
    # Rounding removes 1e-17 noise, which the SVM would otherwise try to fit.
    return probabilities.mean(axis=-1).round(12)


def all_zeros_outcome(probabilities: np.ndarray) -> np.ndarray:
    return probabilities[..., 0].round(12)


def main() -> None:
    print("seed   v1: mean over outcomes   fixed: P(|0000>)")
    for seed in range(1001, 1007):
        splits = prepare_data(DataConfig(), seed)
        train = outcome_probabilities(splits.train.features, splits.train.features)
        test = outcome_probabilities(splits.test.features, splits.train.features)
        scores = []
        for reduce in (average_all_outcomes, all_zeros_outcome):
            svc = SVC(kernel="precomputed", C=1.0).fit(reduce(train), splits.train.labels)
            scores.append(accuracy_score(splits.test.labels, svc.predict(reduce(test))))
        print(f"{seed}   {scores[0]:>22.2%}   {scores[1]:>16.2%}")
    averaged = train.mean(axis=-1)
    print(f"\nv1 kernel range: [{averaged.min():.6f}, {averaged.max():.6f}] = 1/16 everywhere")


if __name__ == "__main__":
    main()
