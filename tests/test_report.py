"""The report is tested on random numbers with the structure of the raw files."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qml_app.report import (
    DOCUMENTS,
    Results,
    _comparison_overview,
    build_report,
    confirmation_table,
    primary_table,
    refresh_document,
    robustness_table,
)
from qml_app.study import Study, load_study

ROOT = Path(__file__).parents[1]
DESIGN = ROOT / "config" / "study.yaml"
CONFIRMATION = ROOT / "config" / "confirmation.yaml"


def write_random_results(study: Study, output: Path) -> None:
    """Every stage of the design, and for the first study the results of the other checks."""
    rng = np.random.default_rng(study.seeds[0])

    def metrics() -> dict[str, float]:
        names = ("accuracy", "f1", "roc_auc", "test_accuracy", "test_f1", "test_roc_auc")
        return {name: float(rng.uniform(0.5, 1)) for name in names}

    def diagnostics() -> dict[str, float]:
        names = ("off_diagonal_mean", "off_diagonal_std", "effective_rank", "target_alignment")
        return {"diagonal_error": 0.0} | {name: float(rng.uniform(0.01, 1)) for name in names}

    def write(stage: str, keys: dict[str, list], make_rows) -> None:
        path = output / "raw" / f"{stage}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tasks = [dict(zip(keys, values, strict=True)) for values in product(*keys.values())]
        time = {"finished": "2026-12-24T01:02:03+00:00"}
        lines = [json.dumps({"key": key, "rows": make_rows(key)} | time) for key in tasks]
        path.write_text("\n".join(lines) + "\n")

    datasets, arms, seeds = list(study.datasets), list(study.arms), study.seeds
    count = len(study.arms["rbf"].candidates)
    candidates = {"candidate": list(range(count)), "seed": study.tuning_seeds}
    write(
        "tune",
        {"dataset": datasets, "arm": arms} | candidates,
        lambda key: [{"fold": fold} | metrics() for fold in range(2)],
    )
    write("main", {"dataset": datasets, "arm": arms, "seed": seeds}, lambda key: [metrics()])
    main = (output / "raw" / "main.jsonl").read_text()
    (output / "raw" / "verify.jsonl").write_text(main)
    tuned = {name: arm.candidates[0] for name, arm in study.arms.items()}
    (output / "tuned.yaml").write_text(yaml.safe_dump(dict.fromkeys(datasets, tuned)))
    (output / "environment.json").write_text(json.dumps({"tune": {"minutes": 90}}))
    check = {"kernel_runs": 10, "identical_accuracy": 10}
    (output / "independent_check.json").write_text(json.dumps(check))
    if study.robustness is None:
        plan = {"commit": "abc1234", "pushed_at": "2026-12-24T00:00:00Z"}
        (output / "plan.json").write_text(json.dumps(plan))
        return

    robustness = study.robustness

    def noisy(key: dict) -> list[dict]:
        rows = []
        for noise, shots in product(robustness.noise, robustness.shots):
            by_c = None if key["arm"] == "vqc" else {str(c): 0.5 for c in (1, 10, 100)}
            rows.append({"noise": noise, "shots": shots, "accuracy_by_c": by_c} | metrics())
        return rows

    write("robustness", {"dataset": datasets, "arm": robustness.arms, "seed": seeds}, noisy)

    design = study.kernels
    kinds = {"v1-bug": "constant", "zz-fixed": "near-identity"}

    def kernels(key: dict) -> list[dict]:
        sweep = [
            {"analysis": "sweep", "arm": arm, "scale": scale}
            | metrics()
            | (diagnostics() if arm in ("zz-tuned", "angle") else {})
            for arm, scale in product(design.sweep_arms, design.scales)
        ]
        known = [
            {"analysis": "known", "arm": arm, "shots": shots, "haar_effective_rank": 0.6}
            | {"verdict": kinds.get(arm, "healthy")}
            | diagnostics()
            for arm, shots in product(["v1-bug", *design.diagnosed_arms], design.shots)
        ]
        return sweep + known

    write("kernels", {"dataset": datasets, "seed": seeds}, kernels)
    (output.parent / "v1_original").mkdir()
    runs = {"vqc": [{"accuracy": 0.7}, {"accuracy": 0.9}]}
    (output.parent / "v1_original" / "results.json").write_text(json.dumps(runs))
    v1 = {"accuracy": 0.5, "f1": 0.0, "roc_auc": 0.5}
    v1 |= {"kernel_spread_train": 1e-16, "kernel_spread_test": 1e-16}
    scores = output.parent / "v1_original" / "kernel_scores.json"
    scores.write_text(json.dumps({"kernel_runs": [v1, v1]}))
    for settings in ("paper_protocol", "v1_repository"):
        folder = output.parent / settings
        folder.mkdir()
        runs = pd.DataFrame({"model": "vqc", "seed": [1, 2], "accuracy": [0.6, 0.8]})
        runs.to_csv(folder / "per_seed.csv", index=False)
    check = {"fits": 10, "identical_accuracy": 9, "mean_difference": 0.0}
    check["largest_absolute_difference"] = 0.1
    (output / "implementation_check.json").write_text(json.dumps(check))


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> Results:
    study = replace(load_study(DESIGN), seeds=[1, 2, 3, 4])
    output = tmp_path_factory.mktemp("results") / "study"
    write_random_results(study, output)
    return Results(study, output)


@pytest.fixture(scope="module")
def confirmation(results) -> Results:
    study = replace(load_study(CONFIRMATION), seeds=[5, 6, 7])
    output = results.path.with_name("confirmation")
    write_random_results(study, output)
    return Results(study, output)


def test_primary_table_holds_the_confirmatory_family(results):
    table = primary_table(results)
    assert len(table) == 6 * 3
    assert (table["p_holm"] >= table["p_value"]).all()
    main = results.rows("main").set_index(["dataset", "arm", "seed"])["accuracy"]
    row = table.iloc[0]
    expected = (main[row["dataset"], row["a"]] - main[row["dataset"], row["b"]]).mean()
    assert row["difference"] == pytest.approx(expected)
    assert results.overlap == {"moons": 0, "circles": 0, "breast_cancer": 80 / 278}


def test_robustness_is_measured_against_the_exact_result(results):
    table = robustness_table(results)
    reference = table[(table["noise"] == 0) & (table["shots"] == "exact")]
    assert (reference["change"] == 0).all()
    assert len(table) == 3 * 5 * 5 * 3


def test_report_writes_everything_and_fills_documents(results, tmp_path):
    (tmp_path / "README.md").write_text(
        "Accuracy <!--n:main/moons/vqc/accuracy-->0%<!--/n-->\n<!--t:accuracy-->old<!--/t-->\n"
    )
    build_report(results.study, results.path, tmp_path / "paper", root=tmp_path)
    assert len(list((tmp_path / "paper" / "tables").glob("*.csv"))) == 13
    names = {p.stem for p in (tmp_path / "paper" / "figures").glob("*.pdf")}
    assert names == {p.stem for p in (tmp_path / "paper" / "figures").glob("*.png")}
    assert len(names) == 6
    numbers = json.loads((results.path / "numbers.json").read_text())
    text = (tmp_path / "README.md").read_text()
    assert f"-->{numbers['main/moons/vqc/accuracy']}<!--" in text
    assert "| Hybrid VQC |" in text and "old" not in text


def test_claims_are_confirmed_by_the_same_result():
    """Rows: same sign, other sign, only one of two claims, equivalence lost, nothing claimed."""
    first = pd.DataFrame({"a": "vqc", "b": "vqc-frozen", "dataset": list("vwxyz")})
    second = first.copy()
    first["difference"], second["difference"] = [3, 3, 1, 0, 3], [2, -2, 1, 3, 3]
    first["p_holm"], second["p_holm"] = [0.01, 0.01, 0.01, 1, 1], [0.01, 0.01, 0.2, 1, 0.01]
    first["p_equivalence"], second["p_equivalence"] = [1, 1, 0.01, 0.01, 1], [1, 1, 0.01, 0.3, 1]
    first["verdict"] = second["verdict"] = ""
    table = confirmation_table(first, second)
    assert table["confirmed"].tolist() == ["yes", "no", "partly", "no", "nothing to confirm"]
    assert table[["differs_first", "differs_again"]].sum().tolist() == [3, 1]
    assert table[["equivalent_first", "equivalent_again"]].sum().tolist() == [2, 1]


def test_report_adds_the_confirmation_run(results, confirmation, tmp_path):
    (tmp_path / "README.md").write_text(
        "<!--n:confirmation/plan/pushed--><!--/n--> <!--n:confirmation/main/first--><!--/n-->"
        "\n<!--t:confirmation--><!--/t-->\n"
    )
    build_report(results.study, results.path, tmp_path / "paper", tmp_path, confirmation)
    text = (tmp_path / "README.md").read_text()
    assert "2026-12-24 00:00:00 UTC" in text and "2026-12-24 01:02:03 UTC" in text
    assert text.count("| Hybrid VQC − VQC, frozen circuit |") == 3
    assert (tmp_path / "paper" / "figures" / "confirmation.pdf").exists()


def test_verdicts_name_the_better_model(results):
    table = primary_table(results).iloc[[12]].assign(verdict="vqc-frozen better, within margin")
    assert (table.iloc[0]["a"], table.iloc[0]["b"]) == ("vqc", "vqc-frozen")
    result = _comparison_overview(table, results.study)["Result"].item()
    assert result == "VQC, frozen circuit better, within margin"


def test_latex_tables_are_plain_ascii(results, confirmation, tmp_path):
    build_report(results.study, results.path, tmp_path / "paper", tmp_path, confirmation)
    tables = list((tmp_path / "paper" / "tables").glob("*.tex"))
    assert len(tables) == 9
    assert all(path.read_text().isascii() for path in tables)


def test_committed_documents_match_the_raw_results(tmp_path):
    """Every marked number and table must follow from results/ and supplement/results/."""
    for name in DOCUMENTS:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    shutil.copytree(ROOT / "results", tmp_path / "results")
    confirmation = Results(load_study(CONFIRMATION), tmp_path / "results/confirmation")
    study, output = load_study(DESIGN), tmp_path / "results/study"
    supplement = ROOT / "supplement/results"
    build_report(study, output, tmp_path / "paper", tmp_path, confirmation, supplement)
    for name in DOCUMENTS:
        assert (tmp_path / name).read_text() == (ROOT / name).read_text(), name


def test_unknown_number_is_an_error():
    with pytest.raises(KeyError):
        refresh_document("<!--n:main/moons/typo-->1<!--/n-->", {}, {})
