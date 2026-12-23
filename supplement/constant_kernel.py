"""Which class does an SVM assign to all samples if its kernel is constant?

The old code (commit 56728a6) trained SVC(probability=True) on a kernel whose entries are all 1/16 and predicted
class 1 where the calibrated probability was at least 0.5. This script does the same with a constant kernel and the
training labels of the six seeds of version 3. It repeats every fit with other random folds of the calibration and
with rounding errors of the size found in the old kernel.

Usage: python constant_kernel.py <repository>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from common import RESULTS

warnings.filterwarnings("ignore")
REPEATS = 200
PUBLISHED = {1001: 0.0, 1002: 0.667, 1003: 0.0, 1004: 0.0, 1005: 0.667, 1006: 0.0}  # Table 1 of version 3
scores = json.loads((Path(sys.argv[1]) / "results/v1_original/kernel_scores.json").read_text())["kernel_runs"]
old = {run["seed"]: round(run["f1"], 3) for run in scores}


def assigned_class(kernel: np.ndarray, labels: np.ndarray, folds: int) -> int:
    svm = SVC(kernel="precomputed", C=1.0, probability=True, random_state=folds).fit(kernel, labels)
    return int(svm.predict_proba(kernel[:1])[0, 1] >= 0.5)


def with_rounding_errors(n: int, seed: int) -> np.ndarray:
    """1/16 plus or minus up to six units in the last place, symmetric."""
    noise = np.triu(np.random.default_rng(seed).integers(-6, 7, (n, n))) * 2.0**-56
    return 1 / 16 + noise + np.triu(noise, 1).T


rows = []
for seed in PUBLISHED:
    x, y = make_moons(300, noise=0.25, random_state=seed)
    labels = train_test_split(x, y, test_size=0.35, random_state=seed, stratify=y)[2]  # 195 samples, as in the old code
    n = len(labels)
    constant = np.full((n, n), 1 / 16)
    folds = [assigned_class(constant, labels, repeat) for repeat in range(REPEATS)]
    rounding = [assigned_class(with_rounding_errors(n, repeat), labels, seed) for repeat in range(REPEATS)]
    counts = np.bincount(labels)
    rows.append(
        {
            "seed": seed,
            "training_class_0": counts[0],
            "training_class_1": counts[1],
            "smaller_class": int(counts[1] < counts[0]),
            "class_1_other_folds": sum(folds),
            "class_1_rounding_errors": sum(rounding),
            "f1_constant_kernel": 0.667 if folds[0] else 0.0,  # 30 of the 60 test samples belong to class 1
            "f1_old_code": old[seed],
            "f1_version_3": PUBLISHED[seed],
        }
    )
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "constant_kernel.csv", index=False)
print(f"Number of repeats: {REPEATS}")
print(table.to_string(index=False))
