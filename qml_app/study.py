"""The v3 study: tuning, main runs, robustness and kernel analysis (docs/protocol.md).

Every stage is a list of independent tasks. Each finished task becomes one line of a JSON-lines
file: its key with seed and hyperparameters, its result rows and the time it finished. An
interrupted stage continues where it stopped, and a task whose hyperparameters have changed is run
again.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.svm import SVC

from qml_app.config import AppConfig
from qml_app.data import DataSplits, Split, prepare_data
from qml_app.evaluation import compute_metrics, write_json
from qml_app.experiment import fit_model
from qml_app.kernels import (
    KernelDiagnostics,
    diagnose_kernel,
    effective_rank,
    haar_kernel,
    mirror_pairs,
    sample_kernel,
    v1_kernel,
)
from qml_app.models import Classifier, HybridVariationalClassifier
from qml_app.noise import noisy_kernels, noisy_outcome_probabilities, scores_from_outcomes
from qml_app.utils.config_utils import override
from qml_app.utils.logging_utils import get_logger

Params = dict[str, Any]
Key = dict[str, Any]
Rows = list[dict[str, Any]]
Tuned = dict[str, dict[str, Params]]

_PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "pennylane")
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@dataclass(frozen=True)
class Arm:
    label: str
    model: str
    candidates: list[Params]
    fixed: Params = field(default_factory=dict)


@dataclass(frozen=True)
class RobustnessDesign:
    arms: list[str]
    shots: list[int | None]
    noise: list[float]
    extra_test_samples: int


@dataclass(frozen=True)
class KernelDesign:
    sweep_arms: list[str]
    scales: list[float | None]
    diagnosed_arms: list[str]
    shots: list[int | None]


@dataclass(frozen=True)
class Study:
    seeds: list[int]
    datasets: dict[str, Params]
    tuning_seeds: list[int]
    folds: int
    arms: dict[str, Arm]
    primary: list[tuple[str, str]]
    exploratory: list[tuple[str, str]]
    equivalence_margin: float
    robustness: RobustnessDesign | None = None
    kernels: KernelDesign | None = None

    def config(self, dataset: str, arm: str, params: Params, pool: str) -> AppConfig:
        """Configuration of one run; later sources override earlier ones."""
        data = {"data.dataset": dataset, "data.pool": pool, "training.device": "cpu"}
        return override(AppConfig(), data | self.datasets[dataset] | self.arms[arm].fixed | params)


def _grid_values(values: list[Any] | dict[str, list[float]]) -> list[Any]:
    if isinstance(values, dict):
        start, stop, count = values["logspace"]
        return [float(f"{v:.4g}") for v in np.logspace(start, stop, int(count))]
    return values


def load_study(path: Path) -> Study:
    """Read the design and check that every arm has the same number of candidates.

    Exploratory comparisons and stages are optional.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    arms = {}
    for name, spec in raw["arms"].items():
        grid = {key: _grid_values(values) for key, values in spec["grid"].items()}
        candidates = [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]
        if len(candidates) != raw["tuning"]["candidates"]:
            raise ValueError(f"Arm {name!r} has {len(candidates)} candidates.")
        arms[name] = Arm(spec["label"], spec["model"], candidates, spec.get("fixed", {}))
    first, last = raw["seeds"]
    return Study(
        seeds=list(range(first, last + 1)),
        datasets=raw["datasets"],
        tuning_seeds=raw["tuning"]["seeds"],
        folds=raw["tuning"]["folds"],
        arms=arms,
        primary=[tuple(pair) for pair in raw["primary"]],
        exploratory=[tuple(pair) for pair in raw.get("exploratory", [])],
        equivalence_margin=raw["equivalence_margin"],
        robustness=RobustnessDesign(**raw["robustness"]) if "robustness" in raw else None,
        kernels=KernelDesign(**raw["kernels"]) if "kernels" in raw else None,
    )


# Task execution -----------------------------------------------------------------------------


def _start_worker() -> None:
    torch.set_num_threads(1)
    get_logger().setLevel(logging.WARNING)


def _read_tasks(path: Path) -> list[dict[str, Any]]:
    """Finished tasks; a last line cut off by an interruption is dropped."""
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            tasks.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return tasks


def _write_tasks(tasks: list[dict[str, Any]], path: Path) -> None:
    path.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")


def load_rows(path: Path) -> pd.DataFrame:
    """All result rows of a stage, each with the key of its task."""
    return pd.DataFrame([task["key"] | row for task in _read_tasks(path) for row in task["rows"]])


def _finished(
    worker: Callable[..., Rows], keys: list[Key], workers: int
) -> Iterator[tuple[Key, Rows]]:
    """Yield every key with its rows, in order of completion. One worker needs no pool."""
    if workers == 1:
        _start_worker()
        yield from ((key, worker(**key)) for key in keys)
        return
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    # Forked workers would inherit the thread state of PyTorch and can deadlock on Linux.
    with ProcessPoolExecutor(workers, get_context("spawn"), initializer=_start_worker) as pool:
        futures = {pool.submit(worker, **key): key for key in keys}
        for future in as_completed(futures):
            yield futures[future], future.result()


def run_tasks(worker: Callable[..., Rows], keys: list[Key], path: Path, workers: int) -> None:
    """Run ``worker(**key)`` for every key that ``path`` does not contain yet.

    Finished tasks that no longer belong to ``keys`` are dropped from the file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    position = {json.dumps(key): index for index, key in enumerate(keys)}
    recorded = _read_tasks(path)
    finished = [task for task in recorded if json.dumps(task["key"]) in position]
    _write_tasks(finished, path)
    done = {json.dumps(task["key"]) for task in finished}
    pending = [key for key in keys if json.dumps(key) not in done]
    dropped = len(recorded) - len(finished)
    print(f"{path.name}: {len(pending)} of {len(keys)} tasks to run, {dropped} outdated dropped")

    start = time.perf_counter()
    with path.open("a", encoding="utf-8") as stream:
        for count, (key, rows) in enumerate(_finished(worker, pending, workers), start=1):
            finished_at = datetime.now(UTC).isoformat(timespec="seconds")
            stream.write(json.dumps({"key": key, "rows": rows, "finished": finished_at}) + "\n")
            stream.flush()
            if count % max(1, len(pending) // 20) == 0:
                minutes = (time.perf_counter() - start) / 60
                remaining = minutes * (len(pending) - count) / count
                print(f"{count}/{len(pending)}, about {remaining:.0f} min left", flush=True)
    _write_tasks(sorted(_read_tasks(path), key=lambda t: position[json.dumps(t["key"])]), path)


# Stages -------------------------------------------------------------------------------------


def _fit_and_score(
    model: str, cfg: AppConfig, splits: DataSplits, seed: int
) -> tuple[Classifier, dict[str, float]]:
    """Fit a model; returns it with its metrics on the scoring set and its details."""
    start = time.perf_counter()
    estimator, details = fit_model(model, cfg, splits, seed)
    seconds = time.perf_counter() - start
    scoring = splits.scoring
    metrics = compute_metrics(scoring.labels, estimator.decision_function(scoring.features))
    return estimator, metrics | {"seconds": round(seconds, 3)} | details


def tuning_task(
    study: Study, dataset: str, arm: str, candidate: int, seed: int, params: Params
) -> Rows:
    cfg = study.config(dataset, arm, params, pool="tuning")
    rows = []
    for fold in range(study.folds):
        splits = prepare_data(cfg.data, seed, fold)
        _, row = _fit_and_score(study.arms[arm].model, cfg, splits, seed)
        rows.append({"fold": fold} | {k: row[k] for k in ("accuracy", "roc_auc", "seconds")})
    return rows


def select_candidates(study: Study, rows: pd.DataFrame) -> Tuned:
    """Candidate with the highest mean accuracy per dataset and arm; ties go to the first."""
    means = rows.groupby(["dataset", "arm", "candidate"])["accuracy"].mean().round(10)
    tuned: Tuned = {}
    for dataset, arm in product(study.datasets, study.arms):
        best = int(means[dataset, arm].idxmax())
        tuned.setdefault(dataset, {})[arm] = dict(study.arms[arm].candidates[best])
    return tuned


def main_task(study: Study, dataset: str, arm: str, seed: int, params: Params) -> Rows:
    cfg = study.config(dataset, arm, params, pool="evaluation")
    splits = prepare_data(cfg.data, seed)
    estimator, row = _fit_and_score(study.arms[arm].model, cfg, splits, seed)
    test_scores = estimator.decision_function(splits.test.features)
    test = compute_metrics(splits.test.labels, test_scores)
    return [row | {f"test_{name}": value for name, value in test.items()}]


def _svm_under_noise(
    kernels: tuple[np.ndarray, np.ndarray],
    train: Split,
    scoring: Split,
    c: float,
    shots: int | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Refit the SVM on a noisy kernel, with the tuned C and with the values of the grid."""
    train_kernel, test_kernel = kernels
    if shots is not None:
        train_kernel = mirror_pairs(sample_kernel(train_kernel, shots, rng))
        test_kernel = sample_kernel(test_kernel, shots, rng)

    def metrics(regularization: float) -> dict[str, float]:
        svc = SVC(kernel="precomputed", C=regularization).fit(train_kernel, train.labels)
        return compute_metrics(scoring.labels, svc.decision_function(test_kernel))

    by_c = {f"{value:g}": metrics(value)["accuracy"] for value in (1, 10, 100, 1000, 10000)}
    diagnostics = diagnose_kernel(train_kernel, train.labels).to_dict()
    return metrics(c) | diagnostics | {"accuracy_by_c": by_c}


def _vqc_under_noise(
    model: HybridVariationalClassifier,
    outcomes: np.ndarray,
    scoring: Split,
    shots: int | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    return compute_metrics(scoring.labels, scores_from_outcomes(model, outcomes, shots, rng))


def robustness_task(study: Study, dataset: str, arm: str, seed: int, params: Params) -> Rows:
    """Accuracy under shot noise and gate noise with all hyperparameters left as tuned.

    Kernel SVMs are refitted on the noisy training kernel. The VQC is trained without noise and
    only evaluated under it.
    """
    design = study.robustness
    cfg = study.config(dataset, arm, params, pool="evaluation")
    if cfg.data.extra_test_samples:
        cfg = override(cfg, {"data.extra_test_samples": design.extra_test_samples})
    splits = prepare_data(cfg.data, seed)
    train, scoring = splits.train, splits.scoring
    estimator, _ = fit_model(study.arms[arm].model, cfg, splits, seed)

    rows = []
    for level, p in enumerate(design.noise):
        if isinstance(estimator, HybridVariationalClassifier):
            outcomes = noisy_outcome_probabilities(estimator, scoring.features, cfg.model, p)
            evaluate = partial(_vqc_under_noise, estimator, outcomes, scoring)
        else:
            kernels = noisy_kernels(estimator.kernel, train.features, scoring.features, p)
            evaluate = partial(_svm_under_noise, kernels, train, scoring, cfg.model.regularization)
        for shots in design.shots:
            rng = np.random.default_rng([seed, level, shots or 0])
            rows.append({"noise": p, "shots": shots} | evaluate(shots, rng))
    return rows


def kernel_task(study: Study, dataset: str, seed: int, params: dict[str, Params]) -> Rows:
    """Accuracy over a sweep of feature scales, and diagnostics of kernels of known kind.

    ``params`` holds the tuned hyperparameters of every arm.
    """
    design = study.kernels
    rows: Rows = []
    for arm, scale in product(design.sweep_arms, design.scales):
        scaled = params[arm] | {"data.feature_scale": scale}
        cfg = study.config(dataset, arm, scaled, pool="evaluation")
        splits = prepare_data(cfg.data, seed)
        _, row = _fit_and_score(study.arms[arm].model, cfg, splits, seed)
        rows.append({"analysis": "sweep", "arm": arm, "scale": scale} | row)

    for arm, shots in product(["v1-bug", *design.diagnosed_arms], design.shots):
        source = "zz-fixed" if arm == "v1-bug" else arm
        cfg = study.config(dataset, source, params[source], pool="evaluation")
        splits = prepare_data(cfg.data, seed)
        if arm == "v1-bug":
            kernel = v1_kernel(splits.train.features, shots, seed)
            diagnostics = diagnose_kernel(kernel, splits.train.labels)
        else:
            shot_cfg = override(cfg, {"model.shots": shots})
            _, details = fit_model(study.arms[arm].model, shot_cfg, splits, seed)
            diagnostics = KernelDiagnostics(**details)
        haar = effective_rank(haar_kernel(len(splits.train), cfg.data.n_qubits, seed))
        rows.append(
            {"analysis": "known", "arm": arm, "shots": shots, "haar_effective_rank": haar}
            | {"verdict": diagnostics.verdict(haar)}
            | diagnostics.to_dict()
        )
    return rows


def stage_keys(study: Study, stage: str, tuned: Tuned) -> list[Key]:
    """The tasks of a stage in their order of appearance in the raw file."""
    if stage == "tune":
        return [
            {"dataset": dataset, "arm": name, "candidate": index, "seed": seed, "params": params}
            for dataset, (name, arm) in product(study.datasets, study.arms.items())
            for index, params in enumerate(arm.candidates)
            for seed in study.tuning_seeds
        ]
    if stage == "kernels":
        return [
            {"dataset": dataset, "seed": seed, "params": tuned[dataset]}
            for dataset, seed in product(study.datasets, study.seeds)
        ]
    arms = study.robustness.arms if stage == "robustness" else study.arms
    return [
        {"dataset": dataset, "arm": arm, "seed": seed, "params": tuned[dataset][arm]}
        for dataset, arm, seed in product(study.datasets, arms, study.seeds)
    ]


def run_stage(stage: str, study: Study, output: Path, workers: int) -> None:
    """Run or resume one stage; ``tune`` also freezes the selected hyperparameters.

    ``verify`` repeats every main run.
    """
    if stage in ("robustness", "kernels") and getattr(study, stage) is None:
        raise ValueError(f"The design has no {stage!r} stage.")
    tuned_path = output / "tuned.yaml"
    if stage != "tune" and not tuned_path.exists():
        raise FileNotFoundError(f"{tuned_path} is missing; run the 'tune' stage first.")
    tuned = {} if stage == "tune" else yaml.safe_load(tuned_path.read_text(encoding="utf-8"))
    worker = {
        "tune": tuning_task,
        "main": main_task,
        "verify": main_task,
        "robustness": robustness_task,
        "kernels": kernel_task,
    }[stage]
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    start = time.perf_counter()
    path = output / "raw" / f"{stage}.jsonl"
    run_tasks(partial(worker, study), stage_keys(study, stage, tuned), path, workers)
    if stage == "tune":
        tuned = select_candidates(study, load_rows(path))
        tuned_path.write_text(yaml.safe_dump(tuned, sort_keys=False), encoding="utf-8")
    _record_environment(stage, output / "environment.json", time.perf_counter() - start, revision)


def _record_environment(stage: str, path: Path, seconds: float, revision: str) -> None:
    """Add versions, code revision and duration of a stage to the environment file."""
    recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    recorded[stage] = {
        "minutes": round(seconds / 60, 1),
        "code_revision": revision,
        "platform": platform.platform(),
        "python": platform.python_version(),
        **{name: version(name) for name in _PACKAGES},
    }
    write_json(recorded, path)
