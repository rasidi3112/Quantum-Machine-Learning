"""Figures of the v3 study, saved as PDF and as PNG with 300 dpi."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

if TYPE_CHECKING:
    from qml_app.report import Results
    from qml_app.study import Study

_INK, _MUTED, _GRID, _BAND = "#191919", "#666666", "#e3e3e3", "#f3f3f3"
_BLUE, _ORANGE, _AQUA, _YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
_SHOTS = {"exact": "#0e3d7e", "1024": "#257de0", "128": "#84b9f3"}
_STUDIES = {"First study": "#8c8c8c", "Confirmation run": _BLUE}

DATASETS = {"moons": "Moons", "circles": "Circles", "breast_cancer": "Breast cancer"}
_FAMILIES = {
    "Quantum kernel SVM": (_BLUE, ("zz-fixed", "zz-tuned", "zz-adaptive", "angle")),
    "Hybrid VQC and ablations": (
        _ORANGE,
        ("vqc-raw", "vqc", "vqc-frozen", "vqc-classical", "vqc-linear", "vqc-frozen-linear"),
    ),
    "Classical": (_AQUA, ("rbf", "mlp", "logreg")),
}
_SWEEP_STYLE = {
    "zz-tuned": ("ZZ kernel", _BLUE, "o"),
    "vqc": ("VQC", _ORANGE, "s"),
    "rbf": ("RBF kernel", _AQUA, "^"),
    "angle": ("Angle kernel", _YELLOW, "D"),
}
_KNOWN_KERNELS = {
    "v1-bug": "Release 1.0.0 (bug)",
    "zz-fixed": "ZZ, unscaled",
    "zz-tuned": "ZZ, tuned",
    "zz-adaptive": "ZZ, adaptive",
    "angle": "Angle, tuned",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titlecolor": _INK,
        "axes.labelcolor": _MUTED,
        "axes.edgecolor": _GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": _GRID,
        "grid.linewidth": 0.8,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.labelcolor": _INK,
        "pdf.fonttype": 42,
    }
)


def _save(figure: plt.Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(folder / f"{name}.png", dpi=300)
    plt.close(figure)


def _dataset_panels(study: Study, height: float, **options) -> tuple[plt.Figure, dict[str, Axes]]:
    figure, axes = plt.subplots(
        1, len(study.datasets), figsize=(10, height), layout="constrained", **options
    )
    for ax, name in zip(axes, study.datasets, strict=True):
        ax.set_title(DATASETS[name])
    return figure, dict(zip(study.datasets, axes, strict=True))


def _line(ax: Axes, x: Iterable[float], runs: pd.DataFrame, column: str, **style) -> None:
    """Mean accuracies in percent with their 95% intervals."""
    mean, low, high = (100 * runs[name] for name in (column, "accuracy_low", "accuracy_high"))
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], linewidth=2, elinewidth=1, **style)


def _reference_line(ax: Axes, value: float, label: str) -> None:
    ax.axvline(value, color=_MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    ax.annotate(
        label,
        (value, 1),
        xycoords=("data", "axes fraction"),
        xytext=(-3, -2),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.5,
        color=_MUTED,
    )


def _accuracy_by_arm(
    study: Study, runs: pd.DataFrame, table: pd.DataFrame, bayes: Mapping[str, float]
) -> plt.Figure:
    """One dot per seed with the mean and its 95% interval."""
    color_of = {arm: color for color, arms in _FAMILIES.values() for arm in arms}
    order = [arm for _, arms in _FAMILIES.values() for arm in arms]
    positions = {arm: len(order) - 1 - index for index, arm in enumerate(order)}
    jitter = np.linspace(-0.28, 0.28, len(study.seeds))
    figure, panels = _dataset_panels(study, 5.2, sharey=True)
    for dataset, ax in panels.items():
        for arm in order:
            values = 100 * runs[(runs["dataset"] == dataset) & (runs["arm"] == arm)]["accuracy"]
            y, color = positions[arm], color_of[arm]
            ax.scatter(values, y + jitter, s=9, color=color, alpha=0.35, linewidth=0, zorder=2)
            row = table[(table["dataset"] == dataset) & (table["arm"] == arm)].iloc[0]
            low, high = 100 * row["accuracy_low"], 100 * row["accuracy_high"]
            ax.plot([low, high], [y, y], color=_INK, linewidth=2, zorder=3)
            mean = 100 * row["accuracy_mean"]
            ax.scatter(mean, y, s=46, color=color, edgecolor="white", linewidth=1.2, zorder=4)
        if dataset in bayes:
            _reference_line(ax, 100 * bayes[dataset], f"Bayes {100 * bayes[dataset]:.1f}%")
        ax.grid(axis="x")
        ax.set_xlabel("Test accuracy (%)")
        ax.set_yticks(list(positions.values()), [study.arms[arm].label for arm in positions])
        ax.tick_params(axis="y", colors=_INK)
        ax.set_ylim(-0.6, len(order) - 0.1)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=color, markersize=7, label=family)
        for family, (color, _) in _FAMILIES.items()
    ]
    handles.append(Line2D([], [], color=_INK, linewidth=2, label="95% confidence interval"))
    figure.legend(handles=handles, loc="outside upper left", ncols=4)
    return figure


def _primary_comparisons(study: Study, tables: Mapping[str, pd.DataFrame]) -> plt.Figure:
    """The comparisons of one study, or of both next to each other.

    The effect of the feature scale is far larger than the rest and has its own axes.
    """
    pairs = study.primary
    margin = 100 * study.equivalence_margin
    colors = _STUDIES if len(tables) > 1 else dict.fromkeys(tables, _BLUE)
    offsets = dict(zip(tables, [0.17, -0.17] if len(tables) > 1 else [0], strict=True))
    blocks = (pairs[:1], pairs[1:])
    figure, axes = plt.subplots(
        2,
        len(study.datasets),
        figsize=(10, 4 if len(tables) == 1 else 4.8),
        sharey="row",
        layout="constrained",
        height_ratios=[1.6, len(pairs) - 1],
    )
    cells = {name: table.set_index(["dataset", "a", "b"]) for name, table in tables.items()}
    for index, (row, block) in enumerate(zip(axes, blocks, strict=True)):
        for ax, dataset in zip(row, study.datasets, strict=True):
            ax.axvspan(-margin, margin, color=_BAND, zorder=0)
            ax.axvline(0, color=_MUTED, linewidth=1, zorder=1)
            for (row_index, pair), name in product(enumerate(reversed(block)), tables):
                cell, color = cells[name].loc[(dataset, *pair)], colors[name]
                y = row_index + offsets[name]
                ax.plot([100 * cell["low"], 100 * cell["high"]], [y, y], color=color, linewidth=2)
                face = color if cell["p_holm"] < 0.05 else "white"
                ring = {"edgecolor": color, "linewidth": 2, "zorder": 3}
                ax.scatter(100 * cell["difference"], y, s=46, color=face, **ring)
            ax.grid(axis="x")
            labels = [f"{study.arms[a].label} − {study.arms[b].label}" for a, b in reversed(block)]
            ax.set_yticks(range(len(block)), labels)
            ax.tick_params(axis="y", colors=_INK)
            ax.set_ylim(-0.6, len(block) - 0.4)
            if index == 0:
                ax.set_title(DATASETS[dataset])
            else:
                ax.set_xlabel("Difference (percentage points)")
    dot = {"marker": "o", "linestyle": "", "markeredgecolor": _BLUE, "markeredgewidth": 2}
    handles = [
        Line2D([], [], color=_BLUE, label="Significant after Holm's correction", **dot),
        Line2D([], [], color="white", label="Not significant", **dot),
        Line2D([], [], color=_BAND, linewidth=8, label=f"Equivalence margin (±{margin:g} points)"),
    ]
    if len(tables) > 1:
        handles += [Line2D([], [], color=colors[n], linewidth=2, label=n) for n in tables]
    figure.legend(handles=handles, loc="outside upper left", ncols=len(handles))
    return figure


def _scale_sweep(study: Study, table: pd.DataFrame) -> plt.Figure:
    """Accuracy and its 95% interval by feature scale; the last tick holds unscaled features."""
    scales = [scale for scale in study.kernels.scales if scale is not None]
    figure, panels = _dataset_panels(study, 3.4)
    for dataset, ax in panels.items():
        for arm, (label, color, marker) in _SWEEP_STYLE.items():
            runs = table[(table["dataset"] == dataset) & (table["arm"] == arm)].set_index("scale")
            style = {"color": color, "marker": marker, "markersize": 6, "markeredgecolor": "white"}
            _line(ax, range(len(scales)), runs.loc[scales], "accuracy", label=label, **style)
            _line(ax, [len(scales) + 0.6], runs.loc[[0.0]], "accuracy", **style)
        ax.axvline(len(scales) - 0.2, color=_GRID, linewidth=0.8)
        ax.set_xticks(
            [*range(len(scales)), len(scales) + 0.6], [f"{s:g}" for s in scales] + ["un-\nscaled"]
        )
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="y")
        ax.set_xlabel("Feature scale (training RMS)")
    next(iter(panels.values())).set_ylabel("Mean test accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=4)
    return figure


def _robustness(study: Study, table: pd.DataFrame) -> plt.Figure:
    design = study.robustness
    figure, axes = plt.subplots(
        len(study.datasets),
        len(design.arms),
        figsize=(10, 6),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for row, dataset in zip(axes, study.datasets, strict=True):
        for ax, arm in zip(row, design.arms, strict=True):
            runs = table[(table["dataset"] == dataset) & (table["arm"] == arm)]
            for shots, color in _SHOTS.items():
                accuracy = runs[runs["shots"] == shots]
                style = {"marker": "o", "markersize": 5, "markeredgecolor": "white"}
                _line(ax, range(len(accuracy)), accuracy, "accuracy_mean", color=color, **style)
            ax.grid(axis="y")
            ax.set_xticks(range(len(design.noise)), [f"{100 * p:g}" for p in design.noise])
            if ax in axes[0]:
                ax.set_title(study.arms[arm].label)
            if ax in axes[-1]:
                ax.set_xlabel("Depolarizing prob. (%)")
        row[0].set_ylabel(f"{DATASETS[dataset]}\nmean accuracy (%)")
    handles = [Line2D([], [], color=c, linewidth=2, label=s) for s, c in _SHOTS.items()]
    figure.legend(handles=handles, loc="outside upper left", ncols=3, title="Shots per circuit")
    return figure


def _kernel_diagnostics(study: Study, rows: pd.DataFrame) -> plt.Figure:
    """Three statistics of kernels of known kind; only exact kernels are drawn."""
    known = rows[(rows["analysis"] == "known") & rows["shots"].isna()].copy()
    known["relative_rank"] = known["effective_rank"] / known["haar_effective_rank"]
    floor = 1 / 16
    panels = (
        ("off_diagonal_mean", "Mean off-diagonal entry", floor, "random states 1/16"),
        ("off_diagonal_std", "Std. dev. of off-diagonal entries", None, ""),
        ("relative_rank", "Effective rank / rank of random states", 0.5, "threshold"),
    )
    markers = dict(zip(study.datasets, ("o", "^", "s"), strict=True))
    figure, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True, layout="constrained")
    for ax, (column, label, reference, name) in zip(axes, panels, strict=True):
        for index, arm in enumerate(_KNOWN_KERNELS):
            for offset, (dataset, marker) in zip((0.22, 0, -0.22), markers.items(), strict=True):
                values = known[(known["arm"] == arm) & (known["dataset"] == dataset)][column]
                y = np.full(len(values), len(_KNOWN_KERNELS) - 1 - index + offset)
                ax.scatter(values, y, s=16, marker=marker, color=_BLUE, alpha=0.45, linewidth=0)
        if reference is not None:
            ax.axvline(reference, color=_MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
            ax.annotate(
                name,
                (reference, 1),
                xycoords=("data", "axes fraction"),
                xytext=(3, -1),
                textcoords="offset points",
                va="top",
                fontsize=7.5,
                color=_MUTED,
            )
        ax.grid(axis="x")
        ax.set_xlabel(label)
        ax.set_ylim(-0.5, len(_KNOWN_KERNELS) - 0.1)
        ax.set_yticks(range(len(_KNOWN_KERNELS) - 1, -1, -1), list(_KNOWN_KERNELS.values()))
        ax.tick_params(axis="y", colors=_INK)
    handles = [
        Line2D([], [], marker=m, linestyle="", color=_BLUE, label=DATASETS[d])
        for d, m in markers.items()
    ]
    figure.legend(handles=handles, loc="outside upper left", ncols=3)
    return figure


def _rank_against_accuracy(study: Study, table: pd.DataFrame) -> plt.Figure:
    figure, panels = _dataset_panels(study, 3.2)
    for dataset, ax in panels.items():
        for arm in ("zz-tuned", "angle"):
            _, color, marker = _SWEEP_STYLE[arm]
            runs = table[(table["dataset"] == dataset) & (table["arm"] == arm)]
            runs = runs.sort_values("effective_rank")
            style = {"marker": marker, "markersize": 6, "markeredgecolor": "white"}
            ax.plot(
                runs["effective_rank"], 100 * runs["accuracy"], color=color, linewidth=2, **style
            )
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y")
        ax.set_xlabel("Effective rank of the training kernel / n")
    next(iter(panels.values())).set_ylabel("Mean test accuracy (%)")
    handles = [
        Line2D([], [], color=c, marker=m, linewidth=2, label=name)
        for name, c, m in (_SWEEP_STYLE["zz-tuned"], _SWEEP_STYLE["angle"])
    ]
    figure.legend(handles=handles, loc="outside upper left", ncols=2)
    return figure


def draw_all(
    study: Study,
    results: Results,
    tables: Mapping[str, pd.DataFrame],
    bayes: Mapping[str, float],
    folder: Path,
) -> None:
    drawn = {
        "accuracy": _accuracy_by_arm(study, results.rows("main"), tables["main_results"], bayes),
        "primary_comparisons": _primary_comparisons(study, {"": tables["primary_comparisons"]}),
        "scale_sweep": _scale_sweep(study, tables["scale_sweep"]),
        "robustness": _robustness(study, tables["robustness"]),
        "kernel_diagnostics": _kernel_diagnostics(study, results.rows("kernels")),
        "rank_against_accuracy": _rank_against_accuracy(study, tables["scale_sweep"]),
    }
    if "confirmation" in tables:
        both = ("primary_comparisons", "confirmation_primary_comparisons")
        compared = dict(zip(_STUDIES, (tables[name] for name in both), strict=True))
        drawn["confirmation"] = _primary_comparisons(study, compared)
    for name, figure in drawn.items():
        _save(figure, folder, name)
