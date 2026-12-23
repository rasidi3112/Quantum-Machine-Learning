"""Compare the evaluation runs on two platforms: macOS arm64 (repository) and Linux x86-64.

The Linux runs in second_platform_runs/ used the code of commit bef569c, the same library versions,
seeds and selected hyperparameters. To repeat them, copy results/study/tuned.yaml (or
results/confirmation/tuned.yaml) to an empty output folder and run the "main" stage of the study.

Usage: python second_platform.py <repository>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATASETS, HERE, PAIRS, RESULTS, STUDIES, holm, main_runs, paired_differences, t_test

NETWORKS = {"vqc", "vqc-frozen", "vqc-classical", "vqc-raw", "vqc-linear", "vqc-frozen-linear", "mlp"}


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    """The 18 planned comparisons with their verdicts."""
    table = pd.DataFrame(
        {"a": a, "b": b, "dataset": dataset} | t_test(paired_differences(runs, dataset, a, b), dataset)
        for a, b in PAIRS
        for dataset in DATASETS
    )
    table["p_holm"] = holm(table.p_value)
    significant, within = table.p_holm < 0.05, table.p_equivalence < 0.05
    better = pd.Series(np.where(table.difference > 0, table.a, table.b))
    table["verdict"] = np.select(
        [significant & within, significant, within],
        [better + " better, within margin", better + " better", "equivalent"],
        "undecided",
    )
    return table


if __name__ == "__main__":
    repository, summary = Path(sys.argv[1]), {}
    for study, folder in STUDIES.items():
        mac = main_runs(repository / "results" / folder / "raw/main.jsonl")
        linux = main_runs(HERE / "second_platform_runs" / f"{study}_main.jsonl")
        both = mac.merge(linux, on=["dataset", "arm", "seed"], suffixes=("_macos", "_linux"), validate="one_to_one")
        assert len(both) == len(mac) == len(linux)
        both["difference"] = both.accuracy_linux - both.accuracy_macos
        both.to_csv(RESULTS / f"platforms_{study}.csv", index=False)
        both["network"] = both.arm.isin(NETWORKS)
        for network, runs in both.groupby("network"):
            means = runs.groupby(["dataset", "arm"])[["accuracy_macos", "accuracy_linux"]].mean()
            summary[f"{study}/{'networks' if network else 'svm_and_logreg'}"] = {
                "runs": len(runs),
                "identical": int((runs.difference == 0).sum()),
                "largest_change_pp": 100 * float(runs.difference.abs().max()),
                "largest_change_of_a_mean_pp": 100 * float(means.diff(axis=1).accuracy_linux.abs().max()),
            }
        columns = ["dataset", "arm", "seed", "accuracy"]
        old, new = (comparisons(both.rename(columns={f"accuracy_{p}": "accuracy"})[columns]) for p in ("macos", "linux"))
        table = old.merge(new, on=["a", "b", "dataset"], suffixes=("_macos", "_linux"))
        table.to_csv(RESULTS / f"platforms_{study}_tests.csv", index=False)
        changed = table[table.verdict_macos != table.verdict_linux]
        summary[f"{study}/tests"] = {"tests": len(table), "same_verdict": len(table) - len(changed)}
        shown = ["a", "b", "dataset", "difference_macos", "difference_linux", "verdict_macos", "verdict_linux"]
        print(study, changed[shown].to_string(), sep="\n")
    (RESULTS / "platforms_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
