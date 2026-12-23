"""Tables, figures and document numbers of the v3 study.

Everything is computed from the raw files of the stages. Results in Markdown files are never
typed: ``<!--n:key-->`` marks a value and ``<!--t:name-->`` a table, and
:func:`refresh_document` fills them in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from qml_app import figures
from qml_app.data import bayes_accuracy, prepare_data
from qml_app.evaluation import write_json
from qml_app.kernels import KernelDiagnostics
from qml_app.stats import holm, mean_interval, paired_comparison
from qml_app.study import Study, load_rows
from qml_app.utils.config_utils import override

DOCUMENTS = (
    "README.md",
    "docs/paper_alignment.md",
    "docs/protocol.md",
    "paper/findings.md",
    "paper/methods.md",
    "paper/related_work.md",
)
_SUMMARY_ARMS = ("zz-fixed", "zz-tuned", "zz-adaptive", "angle", "vqc", "rbf", "mlp", "logreg")
# Kernels whose failure is known by construction; all other diagnosed kernels were tuned.
_KNOWN_KINDS = {"v1-bug": "constant", "zz-fixed": "near-identity"}
_DIAGNOSTICS = (
    "diagonal_error",
    "off_diagonal_mean",
    "off_diagonal_std",
    "effective_rank",
    "target_alignment",
)


@dataclass(frozen=True)
class Results:
    """Raw rows of every stage and the overlap correction of every dataset."""

    study: Study
    path: Path

    def rows(self, stage: str) -> pd.DataFrame:
        return load_rows(self.path / "raw" / f"{stage}.jsonl")

    @cached_property
    def overlap(self) -> dict[str, float]:
        """Test size over training size where splits share rows, else 0."""
        cfg = self.study.config("breast_cancer", "rbf", {}, pool="evaluation")
        splits = prepare_data(cfg.data, seed=0)
        shared = len(splits.test) / len(splits.train)
        return {name: shared if name == "breast_cancer" else 0.0 for name in self.study.datasets}


# Tables -------------------------------------------------------------------------------------


def main_table(results: Results) -> pd.DataFrame:
    """Mean, standard deviation and 95% interval of every metric, dataset and arm."""
    main = results.rows("main").groupby(["dataset", "arm"])
    rows = []
    for dataset, arm in product(results.study.datasets, results.study.arms):
        runs = main.get_group((dataset, arm))
        row = {"dataset": dataset, "arm": arm, "seeds": len(runs)}
        for metric in ("accuracy", "f1", "roc_auc", "test_accuracy"):
            interval = mean_interval(runs[metric], results.overlap[dataset])
            row |= {
                f"{metric}_mean": interval.mean,
                f"{metric}_std": interval.std,
                f"{metric}_low": interval.low,
                f"{metric}_high": interval.high,
            }
        row |= {"accuracy_min": runs["accuracy"].min(), "accuracy_max": runs["accuracy"].max()}
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(results: Results, pairs: Iterable[tuple[str, str]]) -> pd.DataFrame:
    """Paired accuracy differences a - b on every dataset."""
    accuracy = results.rows("main").pivot(
        index=["dataset", "seed"], columns="arm", values="accuracy"
    )
    rows = []
    for (a, b), dataset in product(pairs, results.study.datasets):
        scores = accuracy.loc[dataset]
        margin = results.study.equivalence_margin
        test = paired_comparison(scores[a], scores[b], results.overlap[dataset], margin)
        rows.append(
            {
                "a": a,
                "b": b,
                "dataset": dataset,
                "difference": test.difference.mean,
                "std": test.difference.std,
                "low": test.difference.low,
                "high": test.difference.high,
                "effect_size": test.effect_size,
                "p_value": test.p_value,
                "p_equivalence": test.p_equivalence,
            }
        )
    return pd.DataFrame(rows)


def primary_table(results: Results) -> pd.DataFrame:
    """The confirmatory comparisons with Holm's correction and their verdicts."""
    table = comparison_table(results, results.study.primary)
    table["p_holm"] = holm(table["p_value"])

    def verdict(row: pd.Series) -> str:
        equivalent = row["p_equivalence"] < 0.05
        if row["p_holm"] < 0.05:
            better = row["a"] if row["difference"] > 0 else row["b"]
            return f"{better} better" + (", within margin" if equivalent else "")
        return "equivalent" if equivalent else "undecided"

    table["verdict"] = table.apply(verdict, axis=1)
    return table


def tuning_table(results: Results) -> pd.DataFrame:
    """Frozen hyperparameters, their tuning accuracy and values at the edge of a grid.

    ``edge_gain`` is the tuning accuracy that is lost without the value at the edge, the largest
    loss if there are several.
    """
    accuracy = results.rows("tune").groupby(["dataset", "arm", "candidate"])["accuracy"].mean()
    tuned = yaml.safe_load((results.path / "tuned.yaml").read_text(encoding="utf-8"))
    rows = []
    for dataset, (name, arm) in product(results.study.datasets, results.study.arms.items()):
        params, scores = tuned[dataset][name], accuracy[dataset, name]
        edges = {}
        for key, value in params.items():
            grid = sorted({candidate[key] for candidate in arm.candidates})
            if len(grid) > 2 and value in (grid[0], grid[-1]):
                others = [scores[i] for i, c in enumerate(arm.candidates) if c[key] != value]
                edges[key.split(".")[1]] = scores.max() - max(others)
        rows.append(
            {
                "dataset": dataset,
                "arm": name,
                "accuracy": scores.max(),
                "hyperparameters": ", ".join(f"{k.split('.')[1]}={v:g}" for k, v in params.items()),
                "at_grid_edge": ", ".join(edges),
                "edge_gain": max(edges.values(), default=np.nan),
            }
        )
    return pd.DataFrame(rows)


def feature_table(results: Results) -> pd.DataFrame:
    """Size of the unscaled features on the training splits of the main runs."""
    rows = []
    for dataset in results.study.datasets:
        cfg = results.study.config(dataset, "zz-fixed", {}, pool="evaluation")
        cfg = override(cfg, {"data.extra_test_samples": 0})
        features = [prepare_data(cfg.data, seed).train.features for seed in results.study.seeds]
        rows.append(
            {
                "dataset": dataset,
                "rms": np.mean([np.sqrt((x**2).mean()) for x in features]),
                "median_maximum": np.median([np.abs(x).max() for x in features]),
            }
        )
    return pd.DataFrame(rows)


def robustness_table(results: Results) -> pd.DataFrame:
    """Accuracy under shots and gate noise and the change from the exact, noiseless result."""
    raw = results.rows("robustness")
    raw["shots"] = raw["shots"].map(_shots_label)
    conditions = raw.set_index(["dataset", "arm", "noise", "shots", "seed"]).sort_index()
    design = results.study.robustness
    rows = []
    for dataset, arm, noise, shots in product(
        results.study.datasets, design.arms, design.noise, map(_shots_label, design.shots)
    ):
        accuracy = conditions.loc[(dataset, arm, noise, shots), "accuracy"]
        exact = conditions.loc[(dataset, arm, 0.0, "exact"), "accuracy"]
        change = paired_comparison(accuracy, exact, results.overlap[dataset]).difference
        rows.append(
            {
                "dataset": dataset,
                "arm": arm,
                "noise": noise,
                "shots": shots,
                "accuracy_mean": accuracy.mean(),
                "accuracy_std": accuracy.std(),
                "change": change.mean,
                "change_low": change.low,
                "change_high": change.high,
            }
        )
    return pd.DataFrame(rows)


def regularization_table(results: Results) -> pd.DataFrame:
    """Accuracy of the kernel SVMs at every value of C without gate noise."""
    raw = results.rows("robustness")
    raw = raw[(raw["noise"] == 0) & raw["accuracy_by_c"].notna()]
    by_c = pd.json_normalize(raw["accuracy_by_c"].tolist()).set_index(raw.index)
    keys = {"dataset": raw["dataset"], "arm": raw["arm"], "shots": raw["shots"].map(_shots_label)}
    return by_c.assign(**keys).groupby(list(keys), sort=False).mean().reset_index()


def sweep_table(results: Results) -> pd.DataFrame:
    """Accuracy and diagnostics over the feature scales; scale 0 stands for unscaled features."""
    raw = results.rows("kernels")
    sweep = raw[raw["analysis"] == "sweep"].copy()
    sweep["scale"] = sweep["scale"].fillna(0.0)
    groups = sweep.groupby(["dataset", "arm", "scale"], sort=False)
    table = groups[["accuracy", *_DIAGNOSTICS]].mean()
    table.insert(1, "accuracy_std", groups["accuracy"].std())
    return table.reset_index()


def diagnostics_table(results: Results) -> pd.DataFrame:
    """Diagnostics and verdicts for kernels of known kind."""
    raw = results.rows("kernels")
    known = raw[raw["analysis"] == "known"].copy()
    known["shots"] = known["shots"].map(_shots_label)
    known["relative_rank"] = known["effective_rank"] / known["haar_effective_rank"]
    groups = known.groupby(["dataset", "arm", "shots"], sort=False)
    table = groups[["diagonal_error", "off_diagonal_mean", "off_diagonal_std"]].mean()
    table["relative_rank_min"] = groups["relative_rank"].min()
    table["relative_rank_max"] = groups["relative_rank"].max()
    verdicts = pd.crosstab([known["dataset"], known["arm"], known["shots"]], known["verdict"])
    return table.join(verdicts).reset_index()


def correlation_table(results: Results) -> pd.DataFrame:
    """Spearman correlation of each diagnostic with accuracy over the scale sweep.

    One coefficient per seed is computed over all scales of both quantum kernels, then averaged.
    """
    raw = results.rows("kernels")
    sweep = raw[(raw["analysis"] == "sweep") & raw["effective_rank"].notna()]
    names = _DIAGNOSTICS[1:]
    rows = []
    for dataset, runs in sweep.groupby("dataset", sort=False):
        for name in names:
            per_seed = [
                stats.spearmanr(run[name], run["accuracy"]).statistic
                for _, run in runs.groupby("seed")
            ]
            interval = mean_interval(per_seed)
            rows.append(
                {
                    "dataset": dataset,
                    "diagnostic": name,
                    "spearman_mean": interval.mean,
                    "spearman_min": min(per_seed),
                    "spearman_max": max(per_seed),
                }
            )
    return pd.DataFrame(rows)


def verdict_table(results: Results) -> pd.DataFrame:
    """Accuracy of the sweep kernels by the verdict of the diagnostic rule (post hoc).

    The loss is the distance to the best scale of the same feature map and seed.
    """
    raw = results.rows("kernels")
    haar = raw[raw["analysis"] == "known"].groupby(["dataset", "seed"])["haar_effective_rank"]
    sweep = raw[(raw["analysis"] == "sweep") & raw["effective_rank"].notna()].copy()
    references = haar.first().loc[list(zip(sweep["dataset"], sweep["seed"], strict=True))]
    sweep["verdict"] = [
        KernelDiagnostics(*values).verdict(reference)
        for *values, reference in zip(*(sweep[n] for n in _DIAGNOSTICS), references, strict=True)
    ]
    best = sweep.groupby(["dataset", "arm", "seed"])["accuracy"].transform("max")
    sweep["loss"] = best - sweep["accuracy"]
    groups = sweep.groupby(["dataset", "verdict"], sort=False)
    table = groups["accuracy"].agg(["size", "mean", "min", "max"]).add_prefix("accuracy_")
    table["loss_mean"], table["loss_max"] = groups["loss"].mean(), groups["loss"].max()
    return table.rename(columns={"accuracy_size": "kernels"}).reset_index()


def reproducibility_table(results: Results) -> pd.DataFrame:
    """Largest metric difference between the main runs and their repetition."""
    keys = ["dataset", "arm", "seed"]
    metrics = ["accuracy", "f1", "roc_auc", "test_accuracy"]
    first = results.rows("main").set_index(keys)[metrics]
    second = results.rows("verify").set_index(keys)[metrics]
    difference = (first.loc[second.index] - second).abs().max(axis=1)
    groups = difference.groupby(level="arm", sort=False)
    return pd.DataFrame(
        {"runs": groups.size(), "identical": groups.agg(lambda d: int((d == 0).sum()))}
        | {"largest_difference": groups.max()}
    ).reset_index()


def _shots_label(shots: float | None) -> str:
    return "exact" if shots is None or np.isnan(shots) else str(int(shots))


# Output -------------------------------------------------------------------------------------


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _points(value: float) -> str:
    return f"{100 * value:+.1f}"


def _markdown(table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(table.columns) + " |", "|---" * len(table.columns) + "|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def _latex(table: pd.DataFrame) -> str:
    """Booktabs table in plain ASCII, so that it compiles with every LaTeX engine."""
    text = table.to_latex(index=False, escape=True)
    for symbol, command in {"−": "$-$", "±": r"$\pm$", "<": "$<$"}.items():
        text = text.replace(symbol, command)
    return re.sub(r"(?<= )-(?=\d)", "$-$", text)


def _accuracy_overview(table: pd.DataFrame, study: Study, arms: Iterable[str]) -> pd.DataFrame:
    """One row per arm, one column per dataset."""
    cells = table.set_index(["arm", "dataset"])
    overview = {"Model": [study.arms[arm].label for arm in arms]}
    for dataset, title in figures.DATASETS.items():
        rows = [cells.loc[(arm, dataset)] for arm in arms]
        overview[title] = [
            f"{100 * row['accuracy_mean']:.1f} ± {100 * row['accuracy_std']:.1f}" for row in rows
        ]
    return pd.DataFrame(overview)


def _comparison_overview(table: pd.DataFrame, study: Study) -> pd.DataFrame:
    labels = {name: arm.label for name, arm in study.arms.items()}
    columns = {
        "Comparison": [f"{labels[r.a]} − {labels[r.b]}" for r in table.itertuples()],
        "Dataset": table["dataset"].map(figures.DATASETS),
        "Difference (pp)": table["difference"].map(_points),
        "95% CI": [f"{_points(r.low)} to {_points(r.high)}" for r in table.itertuples()],
        "d": table["effect_size"].map("{:+.2f}".format),
        "p": table["p_value"].map(_p),
    }
    if "p_holm" in table:
        columns |= {"p (Holm)": table["p_holm"].map(_p)}
    columns |= {"p (equivalence)": table["p_equivalence"].map(_p)}
    if "verdict" in table:
        columns |= {"Result": table["verdict"].replace(labels, regex=True)}
    return pd.DataFrame(columns)


def _tuning_overview(table: pd.DataFrame, study: Study) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Dataset": table["dataset"].map(figures.DATASETS),
            "Model": table["arm"].map({name: arm.label for name, arm in study.arms.items()}),
            "Selected": table["hyperparameters"],
            "Tuning accuracy": table["accuracy"].map("{:.1%}".format),
            "At grid edge": table["at_grid_edge"],
            "Edge gain (pp)": (100 * table["edge_gain"]).map("{:.1f}".format).replace("nan", ""),
        }
    )


def _robustness_overview(table: pd.DataFrame, study: Study) -> pd.DataFrame:
    """Mean accuracy in percent under selected conditions (gate noise, shots)."""
    conditions = {
        "Exact": (0.0, "exact"),
        "1024 shots": (0.0, "1024"),
        "128 shots": (0.0, "128"),
        "Noise 0.1%": (0.001, "exact"),
        "Noise 1%": (0.01, "exact"),
        "Noise 1%, 1024 shots": (0.01, "1024"),
    }
    means = table.set_index(["dataset", "arm", "noise", "shots"])["accuracy_mean"]
    return pd.DataFrame(
        {"Dataset": figures.DATASETS[dataset], "Model": study.arms[arm].label}
        | {name: f"{100 * means[(dataset, arm, *key)]:.1f}" for name, key in conditions.items()}
        for dataset, arm in product(study.datasets, study.robustness.arms)
    )


def collect_numbers(tables: Mapping[str, pd.DataFrame]) -> dict[str, str]:
    """Formatted value for every key that a document may refer to."""
    numbers = {}
    for r in tables["main_results"].itertuples():
        key = f"main/{r.dataset}/{r.arm}"
        numbers[f"{key}/accuracy"] = f"{100 * r.accuracy_mean:.1f}%"
        numbers[f"{key}/std"] = f"{100 * r.accuracy_std:.1f}%"
        numbers[f"{key}/ci"] = f"{100 * r.accuracy_low:.1f}–{100 * r.accuracy_high:.1f}%"
        numbers[f"{key}/minimum"] = f"{100 * r.accuracy_min:.1f}%"
        numbers[f"{key}/auc"] = f"{r.roc_auc_mean:.3f}"
        numbers[f"{key}/test60"] = f"{100 * r.test_accuracy_mean:.1f}%"
    for name in ("primary_comparisons", "exploratory_comparisons"):
        for r in tables[name].itertuples():
            key = f"diff/{r.dataset}/{r.a}/{r.b}"
            numbers[key] = f"{_points(r.difference)} pp"
            numbers[f"{key}/ci"] = f"{_points(r.low)} to {_points(r.high)}"
            numbers[f"{key}/d"] = f"{r.effect_size:+.2f}"
            numbers[f"{key}/p"] = _p(r.p_value)
            numbers[f"{key}/equivalence"] = _p(r.p_equivalence)
            if name == "primary_comparisons":
                numbers[f"{key}/holm"] = _p(r.p_holm)
    for r in tables["robustness"].itertuples():
        key = f"noise/{r.dataset}/{r.arm}/{r.noise:g}/{r.shots}"
        numbers[key] = f"{100 * r.accuracy_mean:.1f}%"
        numbers[f"{key}/change"] = f"{_points(r.change)} pp"
        numbers[f"{key}/ci"] = f"{_points(r.change_low)} to {_points(r.change_high)}"
    for _, row in tables["robustness_by_c"].iterrows():
        dataset, arm, shots, *accuracies = row
        for c, accuracy in zip(row.index[3:], accuracies, strict=True):
            numbers[f"by_c/{dataset}/{arm}/{shots}/{c}"] = f"{100 * accuracy:.1f}%"
    for r in tables["scale_sweep"].itertuples():
        scale = "unscaled" if r.scale == 0 else f"{r.scale:g}"
        numbers[f"sweep/{r.dataset}/{r.arm}/{scale}"] = f"{100 * r.accuracy:.1f}%"
    for r in tables["kernel_diagnostics"].itertuples():
        key = f"kernel/{r.dataset}/{r.arm}/{r.shots}"
        numbers[f"{key}/diagonal_error"] = f"{r.diagonal_error:.3f}"
        numbers[f"{key}/mean"] = f"{r.off_diagonal_mean:.4f}"
        numbers[f"{key}/std"] = f"{r.off_diagonal_std:.4f}"
        numbers[f"{key}/rank"] = f"{r.relative_rank_min:.2f}–{r.relative_rank_max:.2f}"
    for r in tables["sweep_verdicts"].itertuples():
        key = f"verdict/{r.dataset}/{r.verdict}"
        numbers[f"{key}/kernels"] = str(r.kernels)
        numbers[f"{key}/accuracy"] = f"{100 * r.accuracy_mean:.1f}%"
        numbers[f"{key}/range"] = f"{100 * r.accuracy_min:.1f}–{100 * r.accuracy_max:.1f}%"
        numbers[f"{key}/loss"] = f"{100 * r.loss_mean:.1f}"
    known = tables["kernel_diagnostics"]
    expected = known["arm"].map(_KNOWN_KINDS).fillna("healthy")
    hits = sum(known.at[index, kind] for index, kind in expected.items())
    numbers["verdict/correct"] = str(hits)
    numbers["verdict/total"] = str(int(known[list(set(expected))].to_numpy().sum()))
    for r in tables["feature_size"].itertuples():
        numbers[f"features/{r.dataset}/rms"] = f"{r.rms:.1f}"
        numbers[f"features/{r.dataset}/maximum"] = f"{r.median_maximum:.0f}"
    for r in tables["diagnostic_correlations"].itertuples():
        numbers[f"spearman/{r.dataset}/{r.diagnostic}"] = f"{r.spearman_mean:+.2f}"
    for r in tables["replication"].itertuples():
        key = f"replication/{r.settings}/{r.model}"
        numbers[key] = f"{100 * r.accuracy_mean:.1f}% ± {100 * r.accuracy_std:.1f}%"
        numbers[f"{key}/minimum"] = f"{100 * r.accuracy_min:.1f}%"
    sweep = tables["scale_sweep"].query("scale > 0")
    for (dataset, arm), runs in sweep.groupby(["dataset", "arm"]):
        best = runs.loc[runs["accuracy"].idxmax(), "scale"]
        numbers[f"sweep/{dataset}/{arm}/best"] = f"{best:g}"
    tuning = tables["tuned_hyperparameters"]
    at_edge = tuning[tuning["at_grid_edge"] != ""]
    numbers["edge/models"], numbers["edge/total"] = str(len(at_edge)), str(len(tuning))
    for name, count in at_edge["at_grid_edge"].str.split(", ").explode().value_counts().items():
        numbers[f"edge/{name}"] = str(count)
    for r in at_edge.itertuples():
        numbers[f"edge/{r.dataset}/{r.arm}"] = f"{100 * r.edge_gain:.1f} pp"
    check = tables["reproducibility"]
    numbers["verify/runs"] = str(check["runs"].sum())
    numbers["verify/identical"] = str(check["identical"].sum())
    numbers["verify/largest"] = f"{check['largest_difference'].max():.2g}"
    return numbers


def refresh_document(text: str, numbers: Mapping[str, str], tables: Mapping[str, str]) -> str:
    """Replace the content of every marker; unknown keys raise a ``KeyError``."""
    text = re.sub(
        r"<!--n:(.+?)-->.*?<!--/n-->",
        lambda m: f"<!--n:{m[1]}-->{numbers[m[1]]}<!--/n-->",
        text,
    )
    return re.sub(
        r"<!--t:(.+?)-->.*?<!--/t-->",
        lambda m: f"<!--t:{m[1]}-->\n{tables[m[1]]}\n<!--/t-->",
        text,
        flags=re.DOTALL,
    )


def replication_table(results: Path) -> pd.DataFrame:
    """Accuracy on the six seeds of the old paper: unchanged v1 code and both sets of settings."""
    original = json.loads((results / "v1_original" / "results.json").read_text(encoding="utf-8"))
    accuracy = mean_interval([run["accuracy"] for run in original["vqc"]])
    rows = [
        {"settings": "v1_original", "model": "vqc", "seeds": accuracy.n}
        | {"accuracy_mean": accuracy.mean, "accuracy_std": accuracy.std}
        | {"accuracy_min": min(run["accuracy"] for run in original["vqc"])}
    ]
    for settings in ("paper_protocol", "v1_repository"):
        runs = pd.read_csv(results / settings / "per_seed.csv")
        for model, accuracy in runs.groupby("model", sort=False)["accuracy"]:
            rows.append(
                {"settings": settings, "model": model, "seeds": len(accuracy)}
                | {"accuracy_mean": accuracy.mean(), "accuracy_std": accuracy.std()}
                | {"accuracy_min": accuracy.min()}
            )
    return pd.DataFrame(rows)


def build_report(study: Study, output: Path, paper: Path, root: Path) -> None:
    """Write all tables and figures to ``paper`` and refresh the numbers in the documents."""
    results = Results(study, output)
    tables = {
        "main_results": main_table(results),
        "primary_comparisons": primary_table(results),
        "exploratory_comparisons": comparison_table(results, study.exploratory),
        "tuned_hyperparameters": tuning_table(results),
        "feature_size": feature_table(results),
        "robustness": robustness_table(results),
        "robustness_by_c": regularization_table(results),
        "scale_sweep": sweep_table(results),
        "kernel_diagnostics": diagnostics_table(results),
        "diagnostic_correlations": correlation_table(results),
        "sweep_verdicts": verdict_table(results),
        "reproducibility": reproducibility_table(results),
        "replication": replication_table(output.parent),
    }
    overviews = {
        "accuracy": _accuracy_overview(tables["main_results"], study, list(study.arms)),
        "summary": _accuracy_overview(tables["main_results"], study, _SUMMARY_ARMS),
        "primary": _comparison_overview(tables["primary_comparisons"], study),
        "exploratory": _comparison_overview(tables["exploratory_comparisons"], study),
        "robustness": _robustness_overview(tables["robustness"], study),
        "tuning": _tuning_overview(tables["tuned_hyperparameters"], study),
    }
    (paper / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(paper / "tables" / f"{name}.csv", index=False, float_format="%.6g")
    for name, table in overviews.items():
        (paper / "tables" / f"{name}.tex").write_text(_latex(table), encoding="utf-8")

    bayes = {
        name: bayes_accuracy(study.config(name, "rbf", {}, "all").data)
        for name in study.datasets
        if name != "breast_cancer"
    }
    figures.draw_all(study, results, tables, bayes, paper / "figures")

    numbers = collect_numbers(tables)
    numbers |= {f"bayes/{name}": f"{100 * value:.1f}%" for name, value in bayes.items()}
    tuned = yaml.safe_load((output / "tuned.yaml").read_text(encoding="utf-8"))
    for dataset, arms in tuned.items():
        for arm, params in arms.items():
            for name, value in params.items():
                numbers[f"tuned/{dataset}/{arm}/{name.split('.')[1]}"] = f"{value:,g}"
    environment = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    hours = sum(stage["minutes"] for stage in environment.values()) / 60
    numbers["environment/hours"] = f"{hours:.1f}"
    check = json.loads((output / "implementation_check.json").read_text(encoding="utf-8"))
    numbers["implementation/fits"] = str(check["fits"])
    numbers["implementation/different"] = str(check["fits"] - check["identical_accuracy"])
    numbers["implementation/largest"] = f"{100 * check['largest_absolute_difference']:.1f} pp"
    numbers["implementation/mean"] = f"{100 * check['mean_difference']:+.2f} pp"
    check = json.loads((output / "independent_check.json").read_text(encoding="utf-8"))
    numbers["independent/runs"] = str(check["kernel_runs"])
    numbers["independent/identical"] = str(check["identical_accuracy"])
    write_json(numbers, output / "numbers.json")
    markdown = {name: _markdown(table) for name, table in overviews.items()}
    for path in (root / name for name in DOCUMENTS if (root / name).exists()):
        text = path.read_text(encoding="utf-8")
        path.write_text(refresh_document(text, numbers, markdown), encoding="utf-8")
