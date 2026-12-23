"""The numbers taken from the supplement of version 4 of the paper."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from qml_app.supplement import supplement_numbers, supplement_tables

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "supplement" / "results"
RAW = {"first_study": "study", "confirmation": "confirmation"}


@pytest.fixture(scope="module")
def numbers() -> dict[str, str]:
    return supplement_numbers(RESULTS)


@pytest.mark.parametrize("study", RAW)
def test_platform_runs_match_the_raw_results(study):
    """The macOS side of the comparison must be the main runs in results/."""
    keys = ["dataset", "arm", "seed"]
    lines = (ROOT / "results" / RAW[study] / "raw/main.jsonl").read_text().splitlines()
    tasks = [json.loads(line) for line in lines]
    main = pd.DataFrame(
        {name: task["key"][name] for name in keys} | {"accuracy": task["rows"][0]["accuracy"]}
        for task in tasks
    ).set_index(keys)["accuracy"]
    platforms = pd.read_csv(RESULTS / f"platforms_{study}.csv").set_index(keys)
    assert len(platforms) == len(main)
    assert (platforms["accuracy_macos"] == main.loc[platforms.index]).all()


def test_platform_counts_follow_from_the_runs(numbers):
    runs = pd.concat(pd.read_csv(RESULTS / f"platforms_{study}.csv") for study in RAW)
    network = runs["arm"].str.startswith("vqc") | (runs["arm"] == "mlp")
    for kind, part in (("networks", runs[network]), ("svm_and_logreg", runs[~network])):
        key = f"supplement/platforms/{kind}"
        assert numbers[f"{key}/runs"] == str(len(part))
        assert numbers[f"{key}/different"] == str((part["difference"] != 0).sum())
    labels = {arm: arm for arm in runs["arm"]}
    changed = supplement_tables(RESULTS, labels)["supplement_platforms"]
    same = int(numbers["supplement/platforms/tests/same"])
    assert len(changed) == int(numbers["supplement/platforms/tests"]) - same


def test_noise_changes_are_measured_against_the_noiseless_kernel(numbers):
    runs = pd.read_csv(RESULTS / "noisy_diagonal.csv")
    runs = runs.query("dataset == 'moons' and arm == 'zz-tuned' and shots == 'exact'")
    means = runs.groupby(["diagonal", "noise"])["accuracy"].mean()
    for rule, name in (("set to 1", "one"), ("measured", "measured")):
        change = 100 * (means[rule, 0.001] - means[rule, 0.0])
        key = f"supplement/noise/moons/zz-tuned/0.001/exact/{name}/change"
        assert numbers[key] == f"{change:+.1f} pp"


def test_smaller_class_decides_the_f1_score():
    table = pd.read_csv(RESULTS / "constant_kernel.csv")
    predicts_class_1 = table["training_class_1"] < table["training_class_0"]
    assert ((table["f1_old_code"] > 0) == predicts_class_1).all()
    assert (table["training_class_0"] + table["training_class_1"] == 195).all()
