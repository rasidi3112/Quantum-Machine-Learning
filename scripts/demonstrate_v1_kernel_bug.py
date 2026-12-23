"""Show why the QSVM of release 1.0.0 always scored 50% accuracy.

The v1 circuit returned the probabilities of all 2**n outcomes and the model averaged them.
Probabilities sum to one, so every kernel entry became 1 / 2**n regardless of the data.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from qml_app.config import DataConfig
from qml_app.data import prepare_data
from qml_app.kernels import FidelityKernel, v1_kernel


def main() -> None:
    print("seed   v1: mean over outcomes   fixed: P(|0000>)")
    for seed in range(1001, 1007):
        splits = prepare_data(DataConfig(), seed)
        train, test = splits.train, splits.test
        n_test = len(test)
        both = v1_kernel(np.vstack([test.features, train.features])).round(12)
        fidelity = FidelityKernel("angle", 4, 2)
        kernels = (
            (both[n_test:, n_test:], both[:n_test, n_test:]),
            (fidelity.matrix(train.features), fidelity.matrix(test.features, train.features)),
        )
        scores = []
        for train_kernel, test_kernel in kernels:
            svc = SVC(kernel="precomputed", C=1.0).fit(train_kernel, train.labels)
            scores.append(accuracy_score(test.labels, svc.predict(test_kernel)))
        print(f"{seed}   {scores[0]:>22.2%}   {scores[1]:>16.2%}")
    print(f"\nv1 kernel range: [{both.min():.6f}, {both.max():.6f}] = 1/16 everywhere")


if __name__ == "__main__":
    main()
