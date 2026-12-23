"""Recompute the kernel runs and primary tests of a study without importing ``qml_app``.

States come from diagonal phase matrices instead of circuits, and the statistics from their
formulas. The result is written to independent_check.json in the result directory.

Usage: python scripts/recompute_independently.py [results/study | results/confirmation]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from functools import reduce
from itertools import combinations, product
from pathlib import Path

import numpy as np
import yaml
from scipy import stats
from sklearn.datasets import load_breast_cancer, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

DATASETS = ("moons", "circles", "breast_cancer")
KERNELS = ("zz-fixed", "zz-tuned", "angle", "rbf")
PRIMARY = (
    ("zz-tuned", "zz-fixed"),
    ("zz-tuned", "rbf"),
    ("vqc", "rbf"),
    ("vqc", "zz-tuned"),
    ("vqc", "vqc-frozen"),
    ("vqc", "vqc-classical"),
)
BITS = np.array(list(product((0, 1), repeat=4)))
HADAMARD = reduce(np.kron, [np.array([[1, 1], [1, -1]]) / np.sqrt(2)] * 4)


def generate(dataset: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "moons":
        return make_moons(n, noise=0.25, random_state=seed)
    return make_circles(n, noise=0.25, factor=0.5, random_state=seed)


def load(dataset: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unscaled training features and labels, then those of the scoring set."""
    if dataset == "breast_cancer":
        x, y = load_breast_cancer(return_X_y=True)
        rows, _ = train_test_split(np.arange(569), test_size=171, random_state=9000, stratify=y)
        x, y = x[rows], y[rows]
    else:
        x, y = generate(dataset, 300, seed)
    n = len(y)
    options = {"random_state": seed}
    rest, test = train_test_split(np.arange(n), test_size=round(0.2 * n), stratify=y, **options)
    train, _ = train_test_split(rest, test_size=round(0.1 * n), stratify=y[rest], **options)
    x_score, y_score = x[test], y[test]
    if dataset != "breast_cancer":
        extra_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
        x_score, y_score = generate(dataset, 2000, extra_seed)
    scaler, powers = StandardScaler().fit(x[train]), PolynomialFeatures(3, include_bias=False)
    expanded = powers.fit_transform(scaler.transform(x[train]))
    pca = PCA(4, random_state=seed).fit(expanded)
    scored = pca.transform(powers.transform(scaler.transform(x_score)))
    return pca.transform(expanded), y[train], scored, y_score


def kernel(name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if name == "rbf":
        return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1))
    if name == "angle":
        return np.prod(np.cos((a[:, None] - b[None]) / 2) ** 2, axis=-1)

    def states(x: np.ndarray) -> np.ndarray:
        phases = 2 * x @ BITS.T
        for i, j in combinations(range(4), 2):
            pair = 2 * (np.pi - x[:, i]) * (np.pi - x[:, j])
            phases = phases + pair[:, None] * (BITS[:, i] ^ BITS[:, j])
        diagonal = np.exp(1j * phases)
        return ((HADAMARD[0] * diagonal) @ HADAMARD) * diagonal

    return np.abs(states(a) @ states(b).conj().T) ** 2


def recompute(results: Path, seeds: Sequence[int] | None = None) -> dict:
    """Compare recomputed with recorded accuracies; ``seeds`` limits the kernel runs."""
    recorded = {}
    for line in (results / "raw" / "main.jsonl").read_text().splitlines():
        task = json.loads(line)
        key = task["key"]
        recorded[key["dataset"], key["arm"], key["seed"]] = task["rows"][0]["accuracy"]
    tuned = yaml.safe_load((results / "tuned.yaml").read_text())
    all_seeds = sorted({seed for _, _, seed in recorded})

    differences = []
    for dataset, seed in product(DATASETS, seeds or all_seeds):
        x_train, y_train, x_score, y_score = load(dataset, seed)
        for arm in (arm for arm in KERNELS if arm in tuned[dataset]):
            params = tuned[dataset][arm]
            scale = params.get("data.feature_scale")
            factor = 1.0 if scale is None else scale / np.sqrt((x_train**2).mean())
            a, b = factor * x_train, factor * x_score
            svc = SVC(kernel="precomputed", C=params["model.regularization"])
            scores = svc.fit(kernel(arm, a, a), y_train).decision_function(kernel(arm, b, a))
            accuracy = ((scores >= 0) == y_score).mean()
            differences.append(abs(accuracy - recorded[dataset, arm, seed]))

    tests = []
    for (a, b), dataset in product(PRIMARY, DATASETS):
        d = np.array([recorded[dataset, a, s] - recorded[dataset, b, s] for s in all_seeds])
        overlap = 80 / 278 if dataset == "breast_cancer" else 0
        error = np.sqrt((1 / len(d) + overlap) * d.var(ddof=1))
        p_value = 2 * stats.t.sf(abs(d.mean() / error), len(d) - 1)
        tests.append({"a": a, "b": b, "dataset": dataset, "p_value": p_value})
        tests[-1]["wilcoxon_p_value"] = stats.wilcoxon(d).pvalue
    adjusted = 0.0
    for rank, test in enumerate(sorted(tests, key=lambda t: t["p_value"])):
        adjusted = max(adjusted, min(1.0, (len(tests) - rank) * test["p_value"]))
        test["p_holm"] = adjusted

    return {
        "kernel_runs": len(differences),
        "identical_accuracy": int(np.sum(np.array(differences) < 1e-12)),
        "largest_absolute_difference": round(float(max(differences)), 6),
        "primary_tests": tests,
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/study")
    check = recompute(folder)
    (folder / "independent_check.json").write_text(json.dumps(check, indent=2) + "\n")
    print({key: value for key, value in check.items() if key != "primary_tests"})
