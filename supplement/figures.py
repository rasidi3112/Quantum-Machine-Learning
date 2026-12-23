"""Figures of the manuscript, drawn from the raw results of the repository.

The unrounded statistics in figure_data/ were written by the report command of the repository.

Usage: python figures.py <repository>
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import t as student_t

from common import main_runs

REPO, HERE = Path(sys.argv[1]).resolve(), Path(__file__).resolve().parent
OUT = HERE / "figures"
WIDTH = 6.3  # text width in inches (A4, margins of 2.5 cm)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#555555", "#dddddd", "#efefef"
DATASETS = {"moons": "Moons", "circles": "Circles", "breast_cancer": "Breast cancer"}

for font in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSerif-*.ttf"):
    font_manager.fontManager.addfont(font)  # any Times-like font works; the fallback is STIX
plt.rcParams.update(
    {
        "font.family": ["Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
    }
)


def save(figure: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(figure)


# Circuits -----------------------------------------------------------------------------------

DATA, TRAINED, FIXED = "#dbe8fa", "#fde1d3", "#ffffff"


class Circuit:
    """Minimal circuit drawing in inches; wires run from top to bottom."""

    def __init__(self, ax: plt.Axes, top: float, spacing: float = 0.31) -> None:
        self.ax, self.y = ax, [top - spacing * k for k in range(4)]

    def gate(self, x: float, wire: int, text: str, width: float, color: str, size=7.4) -> None:
        box = Rectangle(
            (x - width / 2, self.y[wire] - 0.105), width, 0.21,
            facecolor=color, edgecolor=INK, linewidth=0.6, zorder=3,
        )
        self.ax.add_patch(box)
        self.ax.text(x, self.y[wire] - 0.005, text, ha="center", va="center", fontsize=size, zorder=4)

    def cnot(self, x: float, control: int, target: int) -> None:
        self.ax.plot([x, x], [self.y[control], self.y[target]], color=INK, linewidth=0.7, zorder=2)
        self.ax.plot(x, self.y[control], "o", color=INK, markersize=3, zorder=4)
        self.ax.plot(x, self.y[target], "o", mfc="white", mec=INK, mew=0.7, markersize=6.4, zorder=3)
        self.ax.plot([x - 0.042, x + 0.042], [self.y[target]] * 2, color=INK, linewidth=0.7, zorder=4)
        self.ax.plot([x, x], [self.y[target] - 0.042, self.y[target] + 0.042], color=INK, linewidth=0.7, zorder=4)

    def wires(self, start: float, end: float) -> None:
        for y in self.y:
            self.ax.plot([start, end], [y, y], color=INK, linewidth=0.6, zorder=1)
            self.ax.text(start - 0.04, y, r"$|0\rangle$", ha="right", va="center", fontsize=8)

    def bracket(self, start: float, end: float, text: str) -> None:
        y = self.y[-1] - 0.2
        self.ax.plot([start, start, end, end], [y + 0.04, y, y, y + 0.04], color=MUTED, linewidth=0.7)
        self.ax.text((start + end) / 2, y - 0.045, text, ha="center", va="top", fontsize=8, color=INK)


def circuits() -> None:
    width, height = 5.4, 3.55
    figure = plt.figure(figsize=(width, height))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")

    ax.text(0.02, 3.45, "(a) Hybrid VQC", fontsize=9, va="center", fontweight="bold")
    vqc = Circuit(ax, 3.18)
    x = 0.54
    for name in ("Z", "Y", "X"):
        for k in range(4):
            vqc.gate(x, k, rf"$R_{name}(x_{k + 1})$", 0.37, DATA)
        x += 0.41
    vqc.bracket(0.36, 1.55, r"encoding, $\times 2$")
    x = 1.86
    for layer, distance in enumerate((1, 2, 3), start=1):
        start = x - 0.2
        for k in range(4):
            vqc.gate(x, k, rf"$R(\theta_{{{layer}{k + 1}}})$", 0.38, TRAINED)
        x += 0.3
        for k in range(4):
            vqc.cnot(x, k, (k + distance) % 4)
            x += 0.165
        vqc.bracket(start, x - 0.085, f"layer {layer}")
        x += 0.17
    vqc.wires(0.3, 4.98)
    for k in range(4):
        ax.text(5.02, vqc.y[k], rf"$\langle Z_{k + 1}\rangle$", ha="left", va="center", fontsize=8)

    ax.text(0.02, 1.66, "(b) ZZFeatureMap", fontsize=9, va="center", fontweight="bold")
    zz = Circuit(ax, 1.39)
    for k in range(4):
        zz.gate(0.45, k, r"$H$", 0.2, FIXED)
        zz.gate(0.79, k, rf"$P(2x_{k + 1})$", 0.4, DATA)
    x = 1.11
    for i, j in itertools.combinations(range(4), 2):
        zz.cnot(x, i, j)
        zz.gate(x + 0.29, j, rf"$P(\varphi_{{{i + 1}{j + 1}}})$", 0.37, DATA)
        zz.cnot(x + 0.58, i, j)
        x += 0.715
    zz.bracket(0.33, 5.3, r"repetition, $\times 2$")
    zz.wires(0.3, 5.36)
    save(figure, "circuits")


# Kernel matrices ----------------------------------------------------------------------------


def kernel_matrices() -> None:
    """The kernel of version 3 and the corrected ZZ kernel on the same training samples."""
    sys.path.insert(0, str(REPO))
    import yaml
    from qml_app.config import DataConfig
    from qml_app.data import prepare_data
    from qml_app.kernels import FidelityKernel, v1_kernel

    seed = 2001
    tuned = yaml.safe_load((REPO / "results/confirmation/tuned.yaml").read_text())["moons"]["zz-tuned"]
    raw = prepare_data(DataConfig(), seed).train
    scaled = prepare_data(DataConfig(feature_scale=tuned["data.feature_scale"]), seed).train
    first = np.argsort(raw.labels, kind="stable")
    # Within a class, neighbouring rows follow the first principal component.
    order = np.concatenate([
        rows[np.argsort(raw.features[rows, 0])] for rows in (first[raw.labels[first] == c] for c in (0, 1))
    ])
    kernel = FidelityKernel("zz", 4, 2)
    panels = (
        ("(a) Version 3", v1_kernel(raw.features)),
        ("(b) Corrected, unscaled", kernel.matrix(raw.features)),
        ("(c) Corrected, tuned scale", kernel.matrix(scaled.features)),
    )
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), layout="constrained")
    for ax, (title, matrix) in zip(axes, panels, strict=True):
        image = ax.imshow(matrix[np.ix_(order, order)], cmap="Blues", vmin=0, vmax=1, interpolation="nearest", rasterized=True)
        half = (raw.labels == 0).sum() - 0.5
        ax.axhline(half, color=INK, linewidth=0.5)
        ax.axvline(half, color=INK, linewidth=0.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([half / 2, half * 1.5], ["class 0", "class 1"])
        ax.set_yticks([half / 2, half * 1.5], ["class 0", "class 1"], rotation=90, va="center")
        ax.tick_params(length=0)
        ax.spines[["top", "right"]].set_visible(True)
    bar = figure.colorbar(image, ax=axes, shrink=0.8, pad=0.015, aspect=16)
    bar.set_label(r"$K(x_i, x_j)$")
    bar.outline.set_linewidth(0.5)
    save(figure, "kernel_matrices")


# Results ------------------------------------------------------------------------------------

LABELS = {
    "zz-fixed": "QSVM, fixed ZZ",
    "zz-tuned": "QSVM, tuned ZZ",
    "vqc": "VQC",
    "vqc-frozen": "VQC, frozen circuit",
    "vqc-classical": "VQC, classical layer",
    "rbf": "RBF-SVM",
}
FAMILY = {"zz-fixed": BLUE, "zz-tuned": BLUE, "vqc": ORANGE, "vqc-frozen": ORANGE, "vqc-classical": ORANGE, "rbf": AQUA}
PAIRS = [
    ("zz-tuned", "zz-fixed", "Tuned ZZ \u2212 fixed ZZ"),
    ("zz-tuned", "rbf", "Tuned ZZ \u2212 RBF-SVM"),
    ("vqc", "rbf", "VQC \u2212 RBF-SVM"),
    ("vqc", "zz-tuned", "VQC \u2212 tuned ZZ"),
    ("vqc", "vqc-frozen", "VQC \u2212 frozen circuit"),
    ("vqc", "vqc-classical", "VQC \u2212 classical layer"),
]


def seeds(runs: pd.DataFrame, bayes: dict[str, float]) -> None:
    """Accuracy of every run of the confirmation study, with box plots."""
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True, layout="constrained")
    order = list(LABELS)
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        for index, arm in enumerate(order):
            values = 100 * runs[(runs.dataset == dataset) & (runs.arm == arm)].accuracy.to_numpy()
            y = len(order) - 1 - index
            jitter = np.random.default_rng(index).uniform(-0.24, 0.24, len(values))
            ax.scatter(values, y + jitter, s=5, color=FAMILY[arm], alpha=0.45, linewidth=0, zorder=2)
            ax.boxplot(
                values, positions=[y], widths=0.62, orientation="horizontal", showfliers=False,
                manage_ticks=False, boxprops={"linewidth": 0.7, "color": INK}, whiskerprops={"linewidth": 0.7, "color": INK},
                capprops={"linewidth": 0.7, "color": INK}, medianprops={"linewidth": 1.3, "color": INK}, zorder=3,
            )
        if dataset in bayes:
            ax.axvline(100 * bayes[dataset], color=MUTED, linewidth=0.8, linestyle=(0, (4, 2)), zorder=1)
        ax.set_title(title)
        ax.grid(axis="x")
        ax.set_yticks(range(len(order)), [LABELS[arm] for arm in reversed(order)])
        ax.tick_params(axis="y", colors=INK, labelsize=8)
        ax.set_xlabel("Test accuracy (%)")
    save(figure, "seeds")


def comparisons(tables: dict[str, pd.DataFrame]) -> None:
    colors = {"First study": "#8a8a8a", "Confirmation run": BLUE}
    figure, axes = plt.subplots(
        2, 3, figsize=(WIDTH, 3.15), sharey="row", layout="constrained", height_ratios=[1.15, 4.6]
    )
    cells = {name: table.set_index(["dataset", "a", "b"]) for name, table in tables.items()}
    for row, block in zip(axes, (PAIRS[:1], PAIRS[1:]), strict=True):
        for ax, dataset in zip(row, DATASETS, strict=True):
            ax.axvspan(-2, 2, color=BAND, zorder=0)
            ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
            for position, (a, b, _) in enumerate(reversed(block)):
                for (name, table), offset in zip(cells.items(), (0.19, -0.19), strict=True):
                    cell, y = table.loc[(dataset, a, b)], position + offset
                    ax.plot([100 * cell.low, 100 * cell.high], [y, y], color=colors[name], linewidth=1.3, zorder=2)
                    face = colors[name] if cell.p_holm < 0.05 else "white"
                    ax.scatter(100 * cell.difference, y, s=17, color=face, edgecolor=colors[name], linewidth=1.2, zorder=3)
            ax.grid(axis="x")
            ax.set_yticks(range(len(block)), [label for _, _, label in reversed(block)])
            ax.tick_params(axis="y", colors=INK, labelsize=8)
            ax.set_ylim(-0.55, len(block) - 0.45)
    for ax, title in zip(axes[0], DATASETS.values(), strict=True):
        ax.set_title(title)
        ax.set_xlim(-4, 38)
        ax.set_xticks([0, 10, 20, 30])
    for ax in axes[1]:
        ax.set_xlabel("Difference (pp)")
    dot = {"marker": "o", "linestyle": "", "markersize": 4.4, "markeredgewidth": 1.2, "markeredgecolor": INK}
    handles = [
        *(Line2D([], [], color=color, linewidth=1.6, label=name) for name, color in colors.items()),
        Line2D([], [], color=INK, label="significant", **dot),
        Line2D([], [], color="white", label="not significant", **dot),
        Patch(facecolor=BAND, label="\u00b12 pp"),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=5, columnspacing=1.2, handlelength=1.5, handletextpad=0.5)
    save(figure, "comparisons")


SWEEP = {
    "zz-tuned": ("ZZ kernel", BLUE, "o"),
    "vqc": ("VQC", ORANGE, "s"),
    "rbf": ("RBF kernel", AQUA, "^"),
    "angle": ("Angle kernel", YELLOW, "D"),
}


def scale_sweep(table: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15), layout="constrained")
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        for arm, (label, color, marker) in SWEEP.items():
            runs = table[(table.dataset == dataset) & (table.arm == arm)].set_index("scale")
            scales = [s for s in runs.index if s > 0]
            style = {"color": color, "marker": marker, "markersize": 3.6, "markeredgecolor": "white", "markeredgewidth": 0.4}
            for x, rows in ((scales, runs.loc[scales]), ([45], runs.loc[[0.0]])):
                mean, low, high = (100 * rows[c] for c in ("accuracy", "accuracy_low", "accuracy_high"))
                ax.errorbar(x, mean, yerr=[mean - low, high - mean], linewidth=1.3, elinewidth=0.6,
                            label=label if len(x) > 1 else None, **style)
        ax.set_xscale("log")
        ax.axvline(21, color="#999999", linewidth=0.6)
        ax.set_xticks([0.01, 0.1, 1, 10, 45], ["0.01", "0.1", "1", "10", "none"])
        ax.set_xlim(0.0075, 75)
        ax.grid(axis="y")
        ax.set_title(title)
        ax.set_xlabel("Feature scale $s$")
    axes[0].set_ylabel("Mean test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4, handlelength=1.8)
    save(figure, "scale_sweep")


def robustness(table: pd.DataFrame, diagonal: pd.DataFrame) -> None:
    """Shots and gate noise: VQC, tuned QSVM as planned, and tuned QSVM with the measured diagonal."""
    measured = diagonal[(diagonal.arm == "zz-tuned") & (diagonal.diagonal == "measured")].copy()
    rows = []
    for (dataset, noise, shots), runs in measured.groupby(["dataset", "noise", "shots"]):
        a, n = runs.accuracy.to_numpy(), len(runs)
        overlap = 80 / 278 if dataset == "breast_cancer" else 0.0
        half = student_t.ppf(0.975, n - 1) * a.std(ddof=1) * np.sqrt(1 / n + overlap)
        rows.append({"dataset": dataset, "arm": "measured", "noise": noise, "shots": shots,
                     "accuracy_mean": a.mean(), "accuracy_low": a.mean() - half, "accuracy_high": a.mean() + half})
    table = pd.concat([table, pd.DataFrame(rows)])
    arms = {"vqc": "VQC", "zz-tuned": "Tuned ZZ,\ndiagonal set to 1", "measured": "Tuned ZZ,\nmeasured diagonal"}
    shades = {"exact": "#0e3d7e", "1024": "#257de0", "128": "#84b9f3"}
    markers = {"exact": "o", "1024": "s", "128": "^"}
    figure, axes = plt.subplots(3, 3, figsize=(WIDTH, 4.3), sharex=True, sharey="row", layout="constrained")
    for row, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        for ax, (arm, label) in zip(row, arms.items(), strict=True):
            for shots, color in shades.items():
                runs = table[(table.dataset == dataset) & (table.arm == arm) & (table.shots == shots)].sort_values("noise")
                assert len(runs) == 5
                mean, low, high = (100 * runs[c] for c in ("accuracy_mean", "accuracy_low", "accuracy_high"))
                ax.errorbar(range(5), mean, yerr=[mean - low, high - mean], color=color, marker=markers[shots],
                            markersize=3.6, markeredgecolor="white", markeredgewidth=0.4, linewidth=1.3, elinewidth=0.6)
            ax.grid(axis="y")
            ax.set_xticks(range(5), ["0", "0.1", "0.3", "1", "3"])
            if ax in axes[0]:
                ax.set_title(label)
            if ax in axes[-1]:
                ax.set_xlabel("Gate noise $p$ (%)")
        row[0].set_ylabel(f"{title}\naccuracy (%)")
    handles = [
        Line2D([], [], color=c, marker=markers[s], markersize=3.6, linewidth=1.3, label="exact" if s == "exact" else f"{s} shots")
        for s, c in shades.items()
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3)
    save(figure, "robustness")


def rank_accuracy(table: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95), layout="constrained")
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        for arm in ("zz-tuned", "angle"):
            label, color, marker = SWEEP[arm]
            runs = table[(table.dataset == dataset) & (table.arm == arm)].sort_values("effective_rank")
            ax.plot(runs.effective_rank, 100 * runs.accuracy, color=color, marker=marker, markersize=3.6,
                    markeredgecolor="white", markeredgewidth=0.4, linewidth=1.3, label=label)
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.1], ["0.01", "0.1"])
        ax.grid(axis="y")
        ax.set_title(title)
        ax.set_xlabel("Effective rank / $n$")
    axes[0].set_ylabel("Mean test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2)
    save(figure, "rank_accuracy")


if __name__ == "__main__":
    data = HERE / "figure_data"
    circuits()
    kernel_matrices()
    seeds(main_runs(REPO / "results/confirmation/raw/main.jsonl"), {"moons": 0.943, "circles": 0.834})
    comparisons({
        "First study": pd.read_csv(data / "primary_comparisons.csv"),
        "Confirmation run": pd.read_csv(data / "confirmation_primary_comparisons.csv"),
    })
    scale_sweep(pd.read_csv(data / "scale_sweep.csv"))
    diagonal = pd.read_csv(HERE / "results/noisy_diagonal.csv", dtype={"shots": str})
    robustness(pd.read_csv(data / "robustness.csv"), diagonal)
    rank_accuracy(pd.read_csv(data / "scale_sweep.csv"))
