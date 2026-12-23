"""Test-set metrics, diagnostic figures and multi-seed statistics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

METRICS = {"accuracy": "Accuracy", "f1": "F1-score", "roc_auc": "ROC-AUC"}

_BLUE, _INK, _MUTED, _GRID = "#2a78d6", "#1f2328", "#6b7280", "#e5e7eb"


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Accuracy, F1 (positive class 1) and ROC-AUC from continuous scores."""
    y_pred = (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def write_json(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_GRID)
    ax.tick_params(colors=_MUTED, length=0)
    ax.title.set_color(_INK)


def plot_diagnostics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, path: Path, title: str
) -> None:
    """Save the ROC curve and the confusion matrix of one run side by side."""
    fig, (ax_roc, ax_cm) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    fpr, tpr, _ = roc_curve(y_true, scores)
    ax_roc.plot(fpr, tpr, color=_BLUE, linewidth=2)
    ax_roc.plot([0, 1], [0, 1], color=_MUTED, linewidth=1, linestyle="--")
    ax_roc.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"ROC curve (AUC = {roc_auc_score(y_true, scores):.3f})",
        aspect="equal",
    )
    _style(ax_roc)

    matrix = confusion_matrix(y_true, scores >= threshold, labels=[0, 1])
    ax_cm.imshow(matrix, cmap="Blues", vmin=0)
    for (row, col), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() * 0.6 else _INK
        ax_cm.text(col, row, str(value), ha="center", va="center", color=color, fontsize=14)
    ax_cm.set(
        xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title="Confusion matrix"
    )
    _style(ax_cm)
    fig.suptitle(title, color=_INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, sample standard deviation and 95% t-interval per model and metric."""
    rows = []
    for model, group in results.groupby("model", sort=False):
        for metric in METRICS:
            values = group[metric].to_numpy()
            n, mean = len(values), values.mean()
            std = values.std(ddof=1) if n > 1 else float("nan")
            half_width = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n) if n > 1 else float("nan")
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "std": std,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                }
            )
    return pd.DataFrame(rows)


def paired_permutation_pvalue(a: np.ndarray, b: np.ndarray, resamples: int = 100_000) -> float:
    """Two-sided sign-flip test for paired samples.

    Up to 16 pairs all sign patterns are enumerated, so six seeds cannot give less than
    2 / 2**6 = 0.031. The number of patterns doubles with every pair, so larger samples
    use ``resamples`` random patterns.
    """
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(differences)

    def at_least_as_extreme(signs: np.ndarray) -> np.ndarray:
        return np.abs(signs @ differences) >= abs(differences.sum()) - 1e-12 * n

    if n <= 16:
        return float(at_least_as_extreme(np.array(list(product((-1, 1), repeat=n)))).mean())
    signs = np.random.default_rng(0).choice((-1, 1), size=(resamples, n))
    return float((at_least_as_extreme(signs).sum() + 1) / (resamples + 1))


def compare_to_reference(results: pd.DataFrame, reference: str = "vqc") -> pd.DataFrame:
    """Paired accuracy difference of every model to ``reference`` across seeds."""
    table = results.pivot(index="seed", columns="model", values="accuracy")
    if reference not in table:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "model": model,
                "reference": reference,
                "mean_accuracy_difference": (table[model] - table[reference]).mean(),
                "p_value": paired_permutation_pvalue(table[model], table[reference]),
            }
            for model in results["model"].unique()
            if model != reference
        ]
    )


def plot_benchmark(results: pd.DataFrame, path: Path, labels: Mapping[str, str]) -> None:
    """Box plots with one dot per seed for each metric."""
    models = list(results["model"].unique())
    fig, axes = plt.subplots(
        1, len(METRICS), figsize=(12, 0.6 * len(models) + 1.4), sharey=True, layout="constrained"
    )
    for ax, (metric, title) in zip(axes, METRICS.items(), strict=True):
        groups = [results.loc[results["model"] == m, metric].to_numpy() for m in models]
        ax.boxplot(
            groups,
            orientation="horizontal",
            widths=0.5,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#dbe9fb", "edgecolor": _BLUE},
            medianprops={"color": _INK, "linewidth": 2},
            whiskerprops={"color": _BLUE},
            capprops={"color": _BLUE},
        )
        for position, values in enumerate(groups, start=1):
            offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(values, position + offsets, s=36, color=_BLUE, edgecolor="white", zorder=3)
        ax.set_yticks(range(1, len(models) + 1), [labels.get(m, m) for m in models])
        ax.set_title(title)
        ax.grid(axis="x", color=_GRID)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].invert_yaxis()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
