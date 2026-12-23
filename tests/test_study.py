from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from multiprocessing import current_process
from pathlib import Path

import pandas as pd
import pytest
import yaml

from qml_app.data import prepare_data
from qml_app.study import (
    RobustnessDesign,
    Study,
    kernel_task,
    load_rows,
    load_study,
    main_task,
    robustness_task,
    run_stage,
    run_tasks,
    select_candidates,
    tuning_task,
)

DESIGN = Path(__file__).parents[1] / "config" / "study.yaml"
CONFIRMATION = DESIGN.with_name("confirmation.yaml")


@pytest.fixture(scope="module")
def study() -> Study:
    """The real design, reduced to cheap arms and small samples."""
    full = load_study(DESIGN)
    kernels = replace(
        full.kernels, sweep_arms=["zz-tuned", "rbf"], scales=[0.1, None], shots=[None, 64]
    )
    return replace(
        full,
        seeds=[1],
        tuning_seeds=[9001],
        datasets={"moons": {"data.extra_test_samples": 100}, "breast_cancer": {}},
        robustness=RobustnessDesign(["zz-tuned", "vqc"], [None, 64], [0.0, 0.01], 20),
        kernels=kernels,
    )


@pytest.fixture(scope="module")
def tuned(study):
    params = {name: arm.candidates[0] for name, arm in study.arms.items()}
    return params | {"vqc": params["vqc"] | {"training.epochs": 2}}


def test_design_is_consistent():
    study = load_study(DESIGN)
    assert study.seeds == list(range(2001, 2031))
    assert {len(arm.candidates) for arm in study.arms.values()} == {30}
    assert {name for pair in study.primary + study.exploratory for name in pair} <= set(study.arms)
    assert not set(study.tuning_seeds) & set(study.seeds)


def test_confirmation_repeats_the_primary_tests_on_new_seeds():
    first, second = load_study(DESIGN), load_study(CONFIRMATION)
    assert second.seeds == list(range(3001, 3031))
    assert {len(arm.candidates) for arm in second.arms.values()} == {54}
    for name in ("primary", "datasets", "equivalence_margin", "tuning_seeds", "folds"):
        assert getattr(second, name) == getattr(first, name), name
    for name, arm in second.arms.items():
        assert (arm.label, arm.model) == (first.arms[name].label, first.arms[name].model)


def test_design_without_exploratory_stages_rejects_them(tmp_path):
    with pytest.raises(ValueError, match="no 'kernels' stage"):
        run_stage("kernels", load_study(CONFIRMATION), tmp_path, workers=1)


def test_tuning_and_main_runs_use_disjoint_breast_cancer_rows(study):
    configs = [study.config("breast_cancer", "rbf", {}, pool) for pool in ("tuning", "evaluation")]
    assert [len(prepare_data(c.data, 1).train) for c in configs] == [120, 278]


def test_tuning_scores_every_fold_and_selection_takes_the_first_best(study):
    params = study.arms["rbf"].candidates[6]
    rows = tuning_task(study, "moons", "rbf", candidate=6, seed=9001, params=params)
    assert [row["fold"] for row in rows] == list(range(5))
    assert all(0.5 < row["accuracy"] <= 1 for row in rows)
    scores = [0.7, 0.9, 0.9] + [0.1] * 27
    table = pd.DataFrame(
        {"dataset": d, "arm": a, "candidate": c, "accuracy": s}
        for d in study.datasets
        for a in study.arms
        for c, s in enumerate(scores)
    )
    assert select_candidates(study, table)["moons"]["rbf"] == study.arms["rbf"].candidates[1]


def test_main_run_is_reproducible(study, tuned):
    params = tuned["zz-tuned"]
    first, second = (main_task(study, "breast_cancer", "zz-tuned", 1, params) for _ in range(2))
    for rows in (first, second):
        rows[0].pop("seconds")
    assert first == second
    assert first[0]["accuracy"] == first[0]["test_accuracy"]


@pytest.mark.parametrize("arm", ["zz-tuned", "vqc"])
def test_robustness_covers_the_design_and_starts_from_the_exact_model(study, tuned, arm):
    rows = robustness_task(study, "moons", arm, 1, tuned[arm])
    assert [(r["noise"], r["shots"]) for r in rows] == [
        (0, None),
        (0, 64),
        (0.01, None),
        (0.01, 64),
    ]
    small = replace(study, datasets={"moons": {"data.extra_test_samples": 20}})
    assert rows[0]["accuracy"] == main_task(small, "moons", arm, 1, tuned[arm])[0]["accuracy"]


def test_kernel_analysis_flags_the_v1_kernel(study, tuned):
    rows = pd.DataFrame(kernel_task(study, "moons", 1, tuned))
    known = rows[rows["analysis"] == "known"].set_index("arm")
    assert set(known.loc["v1-bug", "verdict"]) == {"constant"}
    assert set(known.loc["zz-fixed", "verdict"]) == {"near-identity"}
    assert len(rows[rows["analysis"] == "sweep"]) == 4


def _square(value: int) -> list[dict[str, int]]:
    return [{"square": value**2}]


def test_interrupted_stage_resumes_and_drops_outdated_tasks(tmp_path):
    path = tmp_path / "stage.jsonl"
    marker = {"key": {"value": 1}, "rows": [{"square": -1}]}
    outdated = {"key": {"value": 7}, "rows": [{"square": 49}]}
    lines = [json.dumps(outdated), json.dumps(marker), '{"key": {"val']
    path.write_text("\n".join(lines))
    run_tasks(_square, [{"value": v} for v in (0, 1, 2)], path, workers=1)
    assert load_rows(path).to_dict("list") == {"value": [0, 1, 2], "square": [0, -1, 4]}
    times = [json.loads(line).get("finished") for line in path.read_text().splitlines()]
    assert times[1] is None and datetime.fromisoformat(times[0]) <= datetime.fromisoformat(times[2])


def _process_type(value: int) -> list[dict[str, str]]:
    return [{"process": type(current_process()).__name__}]


def test_workers_do_not_inherit_threads(tmp_path):
    """Forked workers copy the thread state of PyTorch and can deadlock on Linux."""
    path = tmp_path / "stage.jsonl"
    run_tasks(_process_type, [{"value": 0}], path, workers=2)
    assert load_rows(path)["process"].tolist() == ["SpawnProcess"]


def test_stage_order_and_frozen_hyperparameters(study, tuned, tmp_path):
    with pytest.raises(FileNotFoundError):
        run_stage("main", study, tmp_path, workers=1)
    cheap = replace(study, arms={k: study.arms[k] for k in ("rbf", "logreg")})
    run_stage("tune", cheap, tmp_path, workers=1)
    frozen = yaml.safe_load((tmp_path / "tuned.yaml").read_text())
    assert frozen["moons"]["rbf"] in study.arms["rbf"].candidates
    run_stage("main", cheap, tmp_path, workers=2)
    assert len(load_rows(tmp_path / "raw" / "main.jsonl")) == 4
    assert {"tune", "main"} == set(json.loads((tmp_path / "environment.json").read_text()))
