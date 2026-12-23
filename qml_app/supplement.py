"""Numbers and tables from the published supplement of version 4 of the paper.

The analyses in ``supplement/`` were added after both studies and are not part of the protocol.
This module only reads their result files. Its values fill markers in the documents, but they are
kept out of ``results/``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from qml_app.figures import DATASETS

_STUDIES = {"first_study": "First study", "confirmation": "Confirmation run"}
_RULES = {"set to 1": "one", "measured": "measured"}


def _points(value: float) -> str:
    return f"{100 * value:+.1f} pp"


def _p(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _noise(folder: Path) -> pd.DataFrame:
    """Means over the seeds of the kernel SVMs under gate noise, for both rules of the diagonal."""
    runs = pd.read_csv(folder / "noisy_diagonal.csv", dtype={"shots": str})
    keys = ["dataset", "arm", "diagonal", "shots", "noise"]
    means = runs.groupby(keys, sort=False)[["accuracy", "mean_diagonal", "smallest_eigenvalue"]]
    table = means.mean().reset_index()
    exact = table[table["noise"] == 0].drop(columns="noise")
    exact = table[keys[:-1]].merge(exact, on=keys[:-1], how="left", validate="m:1")
    return table.assign(change=table["accuracy"] - exact["accuracy"])


def _changed_conclusions(folder: Path) -> pd.DataFrame:
    tests = [
        pd.read_csv(folder / f"platforms_{study}_tests.csv").assign(study=title)
        for study, title in _STUDIES.items()
    ]
    table = pd.concat(tests, ignore_index=True)
    return table[table["verdict_macos"] != table["verdict_linux"]]


def supplement_numbers(folder: Path) -> dict[str, str]:
    """Formatted values for the markers ``<!--n:supplement/...-->``."""
    numbers = {}
    noise = _noise(folder)
    for r in noise.itertuples():
        key = f"noise/{r.dataset}/{r.arm}/{r.noise:g}/{r.shots}/{_RULES[r.diagonal]}"
        numbers[key] = f"{100 * r.accuracy:.1f}%"
        numbers[f"{key}/change"] = _points(r.change)
        numbers[f"{key}/diagonal"] = f"{r.mean_diagonal:.2f}"
        numbers[f"{key}/eigenvalue"] = f"{r.smallest_eigenvalue:+.2f}"
    for arm, runs in noise[(noise["shots"] == "exact") & (noise["noise"] <= 0.01)].groupby("arm"):
        for rule, part in runs.groupby("diagonal"):
            largest = 100 * part["change"].abs().max()
            numbers[f"noise/largest/{arm}/{_RULES[rule]}"] = f"{largest:.1f} pp"

    summary = json.loads((folder / "platforms_summary.json").read_text(encoding="utf-8"))
    for kind in ("svm_and_logreg", "networks"):
        parts = [summary[f"{study}/{kind}"] for study in _STUDIES]
        runs, identical = (sum(part[name] for part in parts) for name in ("runs", "identical"))
        largest = max(part["largest_change_pp"] for part in parts)
        mean = max(part["largest_change_of_a_mean_pp"] for part in parts)
        numbers |= {f"platforms/{kind}/runs": str(runs)}
        numbers |= {f"platforms/{kind}/identical": str(identical)}
        numbers |= {f"platforms/{kind}/different": str(runs - identical)}
        numbers |= {f"platforms/{kind}/largest": f"{largest:.1f} pp"}
        numbers |= {f"platforms/{kind}/largest_mean": f"{mean:.1f} pp"}
    tests = [summary[f"{study}/tests"] for study in _STUDIES]
    numbers["platforms/tests"] = str(sum(test["tests"] for test in tests))
    numbers["platforms/tests/same"] = str(sum(test["same_verdict"] for test in tests))
    for study in _STUDIES:
        for r in pd.read_csv(folder / f"platforms_{study}_tests.csv").itertuples():
            key = f"platforms/{study}/{r.dataset}/{r.a}/{r.b}"
            numbers[key] = _points(r.difference_linux)
            numbers[f"{key}/holm"] = _p(r.p_holm_linux)
        for (dataset, arm), runs in pd.read_csv(folder / f"platforms_{study}.csv").groupby(
            ["dataset", "arm"]
        ):
            worst = runs.loc[runs["difference"].abs().idxmax()]
            numbers[f"platforms/{study}/{dataset}/{arm}/worst"] = _points(worst["difference"])
            numbers[f"platforms/{study}/{dataset}/{arm}/worst/seed"] = str(worst["seed"])

    for r in pd.read_csv(folder / "extra_checks_variances.csv").itertuples():
        numbers[f"variance/{r.study}/{r.dataset}"] = _p(r.p_value)
    linux = pd.read_csv(folder / "old_kernel_linux.csv")
    numbers["old_kernel/auc"] = f"{linux['roc_auc'].min():.2f}–{linux['roc_auc'].max():.2f}"
    return {f"supplement/{key}": value for key, value in numbers.items()}


def supplement_tables(folder: Path, labels: Mapping[str, str]) -> dict[str, pd.DataFrame]:
    """Tables for the markers ``<!--t:supplement_...-->``; ``labels`` names the models."""
    noise = _noise(folder)
    noise = noise[(noise["arm"] == "zz-tuned") & (noise["shots"] != "128")]
    noise["accuracy"] = (100 * noise["accuracy"]).map("{:.1f}".format)
    noise["Dataset"] = noise["dataset"].map(DATASETS)
    noise["Shots"], noise["Diagonal"] = noise["shots"], noise["diagonal"]
    diagonal = noise.pivot(
        index=["Dataset", "Shots", "Diagonal"], columns="noise", values="accuracy"
    ).reindex(pd.MultiIndex.from_product([DATASETS.values(), ["exact", "1024"], _RULES]))
    diagonal.columns = [f"p = {100 * p:g}%" for p in diagonal.columns]
    diagonal.index.names = ["Dataset", "Shots", "Diagonal"]

    changed = _changed_conclusions(folder)

    def result(platform: str) -> list[str]:
        columns = [f"{name}_{platform}" for name in ("difference", "p_holm", "verdict")]
        cells = []
        for difference, p, verdict in changed[columns].itertuples(index=False):
            name, _, rest = verdict.partition(" better")
            text = f"{labels[name]} better{rest}" if name in labels else verdict
            cells.append(f"{_points(difference)}, p {'' if p < 0.001 else '= '}{_p(p)}, {text}")
        return cells

    platforms = pd.DataFrame(
        {
            "Comparison": [f"{labels[r.a]} − {labels[r.b]}" for r in changed.itertuples()],
            "Dataset": changed["dataset"].map(DATASETS),
            "Study": changed["study"],
            "Apple M1, macOS": result("macos"),
            "Intel, Linux": result("linux"),
        }
    )

    kernel = pd.read_csv(folder / "constant_kernel.csv")
    linux = pd.read_csv(folder / "old_kernel_linux.csv").set_index("seed").loc[kernel["seed"]]
    constant = pd.DataFrame(
        {
            "Seed": kernel["seed"],
            "Training samples, class 0 / 1": [
                f"{r.training_class_0} / {r.training_class_1}" for r in kernel.itertuples()
            ],
            "Predicted class": (kernel["f1_constant_kernel"] > 0).astype(int),
            "F1, version 3": kernel["f1_version_3"].map("{:.3f}".format),
            "F1, old code, macOS": kernel["f1_old_code"].map("{:.3f}".format),
            "F1, old code, Linux": linux["f1"].map("{:.3f}".format).to_numpy(),
            "Class 1 with other folds (of 200)": kernel["class_1_other_folds"],
            "Class 1 with rounding errors (of 200)": kernel["class_1_rounding_errors"],
        }
    )
    return {
        "supplement_diagonal": diagonal.reset_index(),
        "supplement_platforms": platforms,
        "supplement_constant_kernel": constant,
    }
