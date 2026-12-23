"""Do the conclusions of the 18 planned comparisons depend on the statistical tests?

Three alternatives per study: Wilcoxon signed-rank tests or sign-flip permutation tests instead of the
paired t-tests on moons and circles (breast cancer keeps the corrected t-test, because its splits
overlap), and Holm-adjusted equivalence tests. The family always has 18 tests. A second table compares
the variance of the VQC and of the tuned QSVM across seeds (Pitman-Morgan test for paired samples).

Usage: python extra_checks.py <repository>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import DATASETS, PAIRS, RESULTS, STUDIES, holm, main_runs, paired_differences, t_test

DRAWS = 400_000


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in PAIRS:
        for dataset in DATASETS:
            d = paired_differences(runs, dataset, a, b)
            test = t_test(d, dataset)
            wilcoxon = permutation = test["p_value"]
            if dataset != "breast_cancer":
                wilcoxon = stats.wilcoxon(d, zero_method="pratt").pvalue
                signs = np.random.default_rng(1).choice([-1, 1], size=(DRAWS, len(d)))
                permutation = (1 + (np.abs(signs @ d) >= abs(d.sum()) - 1e-12).sum()) / (DRAWS + 1)
            rows.append(
                {"dataset": dataset, "a": a, "b": b, "difference": test["difference"], "t_test": test["p_value"]}
                | {"wilcoxon": wilcoxon, "permutation": permutation, "equivalence": test["p_equivalence"]}
            )
    table = pd.DataFrame(rows)
    for name in ("t_test", "wilcoxon", "permutation", "equivalence"):
        table[f"{name}_holm"] = holm(table[name])
    for name in ("wilcoxon", "permutation"):
        table[f"{name}_same_conclusion"] = (table[f"{name}_holm"] < 0.05) == (table.t_test_holm < 0.05)
    table["equivalence_kept"] = (table.equivalence < 0.05) == (table.equivalence_holm < 0.05)
    return table


def variances(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in ("moons", "circles"):
        table = runs[runs.dataset == dataset].pivot(index="seed", columns="arm", values="accuracy")
        x, y = table["vqc"], table["zz-tuned"]
        p = stats.pearsonr(x - y, x + y).pvalue
        rows.append({"dataset": dataset, "std_vqc": x.std(), "std_zz_tuned": y.std(), "p_value": p})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tests, spreads = [], []
    for study, folder in STUDIES.items():
        runs = main_runs(Path(sys.argv[1]) / "results" / folder / "raw/main.jsonl")
        tests.append(comparisons(runs).assign(study=study))
        spreads.append(variances(runs).assign(study=study))
    tests, spreads = pd.concat(tests), pd.concat(spreads)
    tests.to_csv(RESULTS / "extra_checks_tests.csv", index=False)
    spreads.to_csv(RESULTS / "extra_checks_variances.csv", index=False)
    shown = ["study", "dataset", "a", "b", "difference", *(c for c in tests if c.endswith(("_holm", "_conclusion", "_kept")))]
    print(tests[shown].round(4).to_string(index=False))
    print(spreads.round(5).to_string(index=False))
