"""Shared helpers: the evaluation runs of the repository and the planned comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
STUDIES = {"first_study": "study", "confirmation": "confirmation"}  # name in the paper: folder
DATASETS = ("moons", "circles", "breast_cancer")
PAIRS = [
    ("zz-tuned", "zz-fixed"),
    ("zz-tuned", "rbf"),
    ("vqc", "rbf"),
    ("vqc", "zz-tuned"),
    ("vqc", "vqc-frozen"),
    ("vqc", "vqc-classical"),
]
MARGIN = 0.02  # equivalence margin in accuracy
OVERLAP = 80 / 278  # test rows / training rows of breast cancer (Nadeau and Bengio 2003)


def main_runs(path: Path) -> pd.DataFrame:
    """The evaluation runs in a raw file of the repository, one row per dataset, model and seed."""
    rows = []
    for line in path.read_text().splitlines():
        task = json.loads(line)
        key, row = task["key"], task["rows"][0]
        rows.append(
            {name: key[name] for name in ("dataset", "arm", "seed")}
            | {name: row.get(name) for name in ("accuracy", "f1", "roc_auc", "epochs")}
        )
    return pd.DataFrame(rows)


def paired_differences(runs: pd.DataFrame, dataset: str, a: str, b: str) -> np.ndarray:
    table = runs[runs.dataset == dataset].pivot(index="seed", columns="arm", values="accuracy")
    return (table[a] - table[b]).to_numpy()


def standard_error(differences: np.ndarray, dataset: str) -> float:
    overlap = OVERLAP if dataset == "breast_cancer" else 0.0
    return differences.std(ddof=1) * np.sqrt(1 / len(differences) + overlap)


def t_test(differences: np.ndarray, dataset: str) -> dict[str, float]:
    """Two-sided t-test, 95% interval and two one-sided tests against the margin."""
    mean, error = differences.mean(), standard_error(differences, dataset)
    t = stats.t(len(differences) - 1)
    return {
        "difference": mean,
        "low": mean - t.ppf(0.975) * error,
        "high": mean + t.ppf(0.975) * error,
        "p_value": 2 * t.sf(abs(mean) / error),
        "p_equivalence": t.sf((MARGIN - abs(mean)) / error),
    }


def holm(p_values: pd.Series) -> np.ndarray:
    values = p_values.to_numpy()
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)).clip(max=1)
    return adjusted
