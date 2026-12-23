"""Tables, figures and document numbers of the v3 study and its confirmation run.

Everything is computed from the raw files of the stages and, for the analyses that were added to
version 4 of the paper, from ``supplement/results``. Results in Markdown files are never
typed: ``<!--n:key-->`` marks a value and ``<!--t:name-->`` a table, and
:func:`refresh_document` fills them in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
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
from qml_app.study import Study, Tuned, load_rows
from qml_app.supplement import supplement_numbers, supplement_tables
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
    def tuned(self) -> Tuned:
        return yaml.safe_load((self.path / "tuned.yaml").read_text(encoding="utf-8"))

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


def confirmation_table(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """The primary comparisons of both studies and whether the claims of the first hold again.

    The first study can claim a significant difference, equivalence, or both about a comparison.
    A difference is confirmed if it is significant again with the same sign.
    """
    kept = ["difference", "p_holm", "p_equivalence", "verdict"]
    keys = ["a", "b", "dataset"]
    table = first[keys + kept].merge(second, on=keys, suffixes=("_first", ""), validate="1:1")
    same_sign = table["difference"] * table["difference_first"] > 0
    claims = {
        "differs": (table["p_holm_first"] < 0.05, same_sign & (table["p_holm"] < 0.05)),
        "equivalent": (table["p_equivalence_first"] < 0.05, table["p_equivalence"] < 0.05),
    }
    made = sum(claim.astype(int) for claim, _ in claims.values())
    held = sum((claim & again).astype(int) for claim, again in claims.values())
    table["confirmed"] = np.select(
        [made == 0, held == made, held > 0], ["nothing to confirm", "yes", "partly"], "no"
    )
    for name, (claim, again) in claims.items():
        table[f"{name}_first"], table[f"{name}_again"] = claim, claim & again
    return table


def tuning_table(results: Results) -> pd.DataFrame:
    """Frozen hyperparameters, their tuning accuracy and values at the edge of a grid.

    ``edge_gain`` is the tuning accuracy that is lost without the value at the edge, the largest
    loss if there are several.
    """
    accuracy = results.rows("tune").groupby(["dataset", "arm", "candidate"])["accuracy"].mean()
    rows = []
    for dataset, (name, arm) in product(results.study.datasets, results.study.arms.items()):
        params, scores = results.tuned[dataset][name], accuracy[dataset, name]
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
        interval = mean_interval(accuracy, results.overlap[dataset])
        rows.append(
            {
                "dataset": dataset,
                "arm": arm,
                "noise": noise,
                "shots": shots,
                "accuracy_mean": interval.mean,
                "accuracy_std": interval.std,
                "accuracy_low": interval.low,
                "accuracy_high": interval.high,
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
    intervals = [mean_interval(runs, results.overlap[key[0]]) for key, runs in groups["accuracy"]]
    for index, name in enumerate(("std", "low", "high"), start=1):
        table.insert(index, f"accuracy_{name}", [getattr(i, name) for i in intervals])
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


def _utc(time: str) -> str:
    return f"{datetime.fromisoformat(time):%Y-%m-%d %H:%M:%S} UTC"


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


def _with_labels(verdicts: pd.Series, labels: Mapping[str, str]) -> pd.Series:
    """Verdicts such as "vqc better" with the label of the model instead of its name."""
    return verdicts.str.replace(r"^\S+(?= better)", lambda m: labels[m[0]], regex=True)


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
        columns |= {"Result": _with_labels(table["verdict"], labels)}
    return pd.DataFrame(columns)


def _confirmation_overview(table: pd.DataFrame, study: Study) -> pd.DataFrame:
    labels = {name: arm.label for name, arm in study.arms.items()}
    first, second = (_with_labels(table[n], labels) for n in ("verdict_first", "verdict"))
    return pd.DataFrame(
        {
            "Comparison": [f"{labels[r.a]} − {labels[r.b]}" for r in table.itertuples()],
            "Dataset": table["dataset"].map(figures.DATASETS),
            "First study (pp)": table["difference_first"].map(_points) + ", " + first,
            "Confirmation (pp)": table["difference"].map(_points) + ", " + second,
            "95% CI": [f"{_points(r.low)} to {_points(r.high)}" for r in table.itertuples()],
            "p (Holm)": table["p_holm"].map(_p),
            "p (equivalence)": table["p_equivalence"].map(_p),
            "Confirmed": table["confirmed"],
        }
    )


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


def shared_numbers(tables: Mapping[str, pd.DataFrame], tuned: Tuned) -> dict[str, str]:
    """Formatted values that both studies have: accuracies, comparisons, tuning, repetition."""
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
        for r in tables[name].itertuples() if name in tables else ():
            key = f"diff/{r.dataset}/{r.a}/{r.b}"
            numbers[key] = f"{_points(r.difference)} pp"
            numbers[f"{key}/ci"] = f"{_points(r.low)} to {_points(r.high)}"
            numbers[f"{key}/d"] = f"{r.effect_size:+.2f}"
            numbers[f"{key}/p"] = _p(r.p_value)
            numbers[f"{key}/equivalence"] = _p(r.p_equivalence)
            if name == "primary_comparisons":
                numbers[f"{key}/holm"] = _p(r.p_holm)
    tuning = tables["tuned_hyperparameters"]
    at_edge = tuning[tuning["at_grid_edge"] != ""]
    numbers["edge/models"], numbers["edge/total"] = str(len(at_edge)), str(len(tuning))
    for name, count in at_edge["at_grid_edge"].str.split(", ").explode().value_counts().items():
        numbers[f"edge/{name}"] = str(count)
    for r in at_edge.itertuples():
        numbers[f"edge/{r.dataset}/{r.arm}"] = f"{100 * r.edge_gain:.1f} pp"
    for r in tuning.itertuples():
        numbers[f"tuned/{r.dataset}/{r.arm}/accuracy"] = f"{100 * r.accuracy:.1f}%"
    for dataset, arms in tuned.items():
        for arm, params in arms.items():
            for name, value in params.items():
                numbers[f"tuned/{dataset}/{arm}/{name.split('.')[1]}"] = f"{value:,g}"
    check = tables["reproducibility"]
    numbers["verify/runs"] = str(check["runs"].sum())
    numbers["verify/identical"] = str(check["identical"].sum())
    numbers["verify/largest"] = f"{check['largest_difference'].max():.2g}"
    return numbers


def exploratory_numbers(tables: Mapping[str, pd.DataFrame]) -> dict[str, str]:
    """Formatted values of the replication and of the analyses that only the first study has."""
    numbers = {}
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
    return numbers


def confirmation_numbers(table: pd.DataFrame, path: Path) -> dict[str, str]:
    """How many claims were confirmed, and when the plan was pushed and the tasks finished."""
    numbers = {}
    for claim in ("differs", "equivalent"):
        numbers[f"claims/{claim}"] = str(table[f"{claim}_first"].sum())
        numbers[f"claims/{claim}/confirmed"] = str(table[f"{claim}_again"].sum())
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    numbers["plan/commit"], numbers["plan/pushed"] = plan["commit"], _utc(plan["pushed_at"])
    for stage in ("tune", "main"):
        lines = (path / "raw" / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines()
        times = [json.loads(line)["finished"] for line in lines]
        numbers[f"{stage}/first"], numbers[f"{stage}/last"] = _utc(min(times)), _utc(max(times))
    return numbers


def _run_numbers(path: Path) -> dict[str, str]:
    """Duration of a study and the independent recomputation of its kernel runs."""
    environment = json.loads((path / "environment.json").read_text(encoding="utf-8"))
    independent = json.loads((path / "independent_check.json").read_text(encoding="utf-8"))
    return {
        "environment/hours": f"{sum(s['minutes'] for s in environment.values()) / 60:.1f}",
        "independent/runs": str(independent["kernel_runs"]),
        "independent/identical": str(independent["identical_accuracy"]),
    }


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


def _check_numbers(output: Path) -> dict[str, str]:
    """Formatted results of the additional checks of the first study and of the v1 code."""
    simulation = json.loads((output / "implementation_check.json").read_text(encoding="utf-8"))
    different = simulation["fits"] - simulation["identical_accuracy"]
    scores = output.parent / "v1_original" / "kernel_scores.json"
    v1 = pd.DataFrame(json.loads(scores.read_text(encoding="utf-8"))["kernel_runs"])
    return {
        "v1/accuracy": f"{100 * v1['accuracy'].mean():.1f}% ± {100 * v1['accuracy'].std():.1f}%",
        "v1/runs": str(len(v1)),
        "v1/class0": str((v1["f1"] == 0).sum()),
        "v1/auc": f"{v1['roc_auc'].min():.2f}–{v1['roc_auc'].max():.2f}",
        "v1/spread": f"{v1[['kernel_spread_train', 'kernel_spread_test']].max().max():.0e}",
        "implementation/fits": str(simulation["fits"]),
        "implementation/different": str(different),
        "implementation/largest": f"{100 * simulation['largest_absolute_difference']:.1f} pp",
        "implementation/mean": f"{100 * simulation['mean_difference']:+.2f} pp",
    }


def _shared_tables(results: Results) -> dict[str, pd.DataFrame]:
    return {
        "main_results": main_table(results),
        "primary_comparisons": primary_table(results),
        "tuned_hyperparameters": tuning_table(results),
        "reproducibility": reproducibility_table(results),
    }


def build_report(
    study: Study,
    output: Path,
    paper: Path,
    root: Path,
    confirmation: Results | None = None,
    supplement: Path | None = None,
) -> None:
    """Write all tables and figures to ``paper`` and refresh the numbers in the documents."""
    results = Results(study, output)
    tables = _shared_tables(results) | {
        "exploratory_comparisons": comparison_table(results, study.exploratory),
        "feature_size": feature_table(results),
        "robustness": robustness_table(results),
        "robustness_by_c": regularization_table(results),
        "scale_sweep": sweep_table(results),
        "kernel_diagnostics": diagnostics_table(results),
        "diagnostic_correlations": correlation_table(results),
        "sweep_verdicts": verdict_table(results),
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
    bayes = {
        name: bayes_accuracy(study.config(name, "rbf", {}, "all").data)
        for name in study.datasets
        if name != "breast_cancer"
    }
    numbers = shared_numbers(tables, results.tuned) | exploratory_numbers(tables)
    numbers |= {f"bayes/{name}": f"{100 * value:.1f}%" for name, value in bayes.items()}
    numbers |= _check_numbers(output) | _run_numbers(output)

    if confirmation is not None:
        second = _shared_tables(confirmation)
        both = confirmation_table(tables["primary_comparisons"], second["primary_comparisons"])
        tables |= {f"confirmation_{name}": table for name, table in second.items()}
        tables["confirmation"] = both
        arms = confirmation.study.arms
        accuracy = _accuracy_overview(second["main_results"], confirmation.study, list(arms))
        tuning = _tuning_overview(second["tuned_hyperparameters"], confirmation.study)
        overviews |= {"confirmation": _confirmation_overview(both, confirmation.study)}
        overviews |= {"confirmation_accuracy": accuracy, "confirmation_tuning": tuning}
        added = shared_numbers(second, confirmation.tuned)
        added |= confirmation_numbers(both, confirmation.path)
        added |= _run_numbers(confirmation.path)
        numbers |= {f"confirmation/{key}": value for key, value in added.items()}

    (paper / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(paper / "tables" / f"{name}.csv", index=False, float_format="%.6g")
    for name, table in overviews.items():
        (paper / "tables" / f"{name}.tex").write_text(_latex(table), encoding="utf-8")
    figures.draw_all(study, results, tables, bayes, paper / "figures")
    write_json(numbers, output / "numbers.json")
    markdown = {name: _markdown(table) for name, table in overviews.items()}
    if supplement is not None:
        labels = {name: arm.label for name, arm in study.arms.items()}
        numbers |= supplement_numbers(supplement)
        added_tables = supplement_tables(supplement, labels)
        markdown |= {name: _markdown(table) for name, table in added_tables.items()}
    for path in (root / name for name in DOCUMENTS if (root / name).exists()):
        text = path.read_text(encoding="utf-8")
        path.write_text(refresh_document(text, numbers, markdown), encoding="utf-8")
