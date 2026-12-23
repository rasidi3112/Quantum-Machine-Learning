from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from typer.testing import CliRunner

from qml_app.benchmark import run_benchmark
from qml_app.evaluation import compute_metrics, paired_permutation_pvalue, summarize
from qml_app.experiment import MODEL_LABELS, evaluate_run, run_directory, run_experiment
from qml_app.main import app
from qml_app.utils.config_utils import save_config


@pytest.mark.parametrize("model", list(MODEL_LABELS))
def test_saved_run_reproduces_its_metrics(model, small_config):
    result = run_experiment(model, small_config, seed=1)
    assert evaluate_run(model, small_config, seed=1) == result.metrics
    assert (run_directory(small_config, model, 1) / "test_predictions.npy").exists()


def test_metrics_on_known_values():
    metrics = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.7, 0.9]), 0.5)
    assert metrics == {"accuracy": 0.75, "f1": pytest.approx(0.8), "roc_auc": 1.0}


def test_summary_uses_sample_standard_deviation():
    frame = pd.DataFrame(
        {"model": "a", "seed": [1, 2], "accuracy": [0.0, 1.0], "f1": 0.5, "roc_auc": 0.5}
    )
    row = summarize(frame).iloc[0]
    assert (row["mean"], row["std"]) == (0.5, pytest.approx(0.7071, abs=1e-4))


def test_permutation_test_bounds():
    a = np.arange(6.0)
    assert paired_permutation_pvalue(a + 1, a) == pytest.approx(2 / 64)
    assert paired_permutation_pvalue(a, a) == 1.0


def test_permutation_test_handles_thirty_seeds():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.05, 30)
    assert paired_permutation_pvalue(noise + 0.1, np.zeros(30)) < 0.001
    centred = noise - noise.mean() + 0.005
    t_test = stats.ttest_1samp(centred, 0).pvalue
    assert paired_permutation_pvalue(centred, np.zeros(30)) == pytest.approx(t_test, abs=0.02)


def test_benchmark_writes_report(small_config, tmp_path):
    small_config.benchmark.models = ["kernel", "svm"]
    results = run_benchmark(small_config, tmp_path / "out")
    assert len(results) == 4
    for name in ("per_seed.csv", "summary.csv", "RESULTS.md", "benchmark.png", "environment.json"):
        assert (tmp_path / "out" / name).exists()


def test_cli_train_then_evaluate(small_config, tmp_path):
    config = tmp_path / "config.yaml"
    save_config(small_config, config)
    runner = CliRunner()
    arguments = ["--model", "kernel", "--config", str(config), "--seed", "5"]
    assert runner.invoke(app, ["evaluate", *arguments]).exit_code != 0
    assert runner.invoke(app, ["train", *arguments]).exit_code == 0
    result = runner.invoke(app, ["evaluate", *arguments])
    assert result.exit_code == 0 and "ROC-AUC" in result.output
    assert runner.invoke(app, ["train", "--model", "nope", "--config", str(config)]).exit_code != 0
