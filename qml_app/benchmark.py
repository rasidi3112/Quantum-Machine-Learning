"""Multi-seed benchmark (paper, Sec. 3.1) and its report."""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from qml_app.config import AppConfig
from qml_app.evaluation import (
    METRICS,
    compare_to_reference,
    plot_benchmark,
    summarize,
    write_json,
)
from qml_app.experiment import model_labels, run_experiment, validate_model_name
from qml_app.utils.config_utils import save_config
from qml_app.utils.logging_utils import get_logger

_PACKAGES = ("numpy", "scikit-learn", "torch", "pennylane")


def _markdown_report(
    results: pd.DataFrame, summary: pd.DataFrame, comparison: pd.DataFrame, labels: dict[str, str]
) -> str:
    seeds = ", ".join(str(s) for s in results["seed"].unique())
    lines = [
        "# Benchmark results",
        "",
        f"Seeds: {seeds}. Values are mean ± sample standard deviation on the test set.",
        "",
        "| Model | Accuracy | F1-score | ROC-AUC |",
        "|---|---|---|---|",
    ]
    cells = summary.set_index(["model", "metric"])
    for model in results["model"].unique():
        row = [labels[model]]
        for metric in METRICS:
            mean, std = cells.loc[(model, metric), ["mean", "std"]]
            row.append(
                f"{mean:.2%} ± {std:.2%}" if metric == "accuracy" else f"{mean:.3f} ± {std:.3f}"
            )
        lines.append("| " + " | ".join(row) + " |")

    if not comparison.empty:
        lines += [
            "",
            f"## Paired comparison with {labels[comparison['reference'].iloc[0]]}",
            "",
            "Exact sign-flip permutation test on per-seed accuracy, not corrected for "
            "multiple comparisons.",
            "",
            "| Model | Mean accuracy difference | p-value |",
            "|---|---|---|",
        ]
        lines += [
            f"| {labels[r.model]} | {100 * r.mean_accuracy_difference:+.2f} pp | {r.p_value:.3f} |"
            for r in comparison.itertuples()
        ]

    lines += [
        "",
        "## Per-seed results",
        "",
        "| Seed | Model | Accuracy | F1-score | ROC-AUC |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.seed} | {labels[r.model]} | {r.accuracy:.2%} | {r.f1:.3f} | {r.roc_auc:.3f} |"
        for r in results.sort_values("seed", kind="stable").itertuples()
    ]
    return "\n".join(lines) + "\n"


def run_benchmark(cfg: AppConfig, output: Path) -> pd.DataFrame:
    """Run every configured model on every seed and write the report to ``output``."""
    logger = get_logger()
    models = [validate_model_name(m) for m in cfg.benchmark.models]
    labels = model_labels(cfg)
    rows = []
    for model in models:
        for seed in cfg.benchmark.seeds:
            result = run_experiment(model, cfg, seed)
            logger.info(f"{model} seed={seed} accuracy={result.metrics['accuracy']:.4f}")
            rows.append(
                {"model": model, "seed": seed}
                | result.metrics
                | {"train_seconds": round(result.train_seconds, 3)}
                | result.details
            )

    results = pd.DataFrame(rows)
    summary = summarize(results)
    comparison = compare_to_reference(results)

    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "per_seed.csv", index=False, float_format="%.6g")
    summary.to_csv(output / "summary.csv", index=False, float_format="%.6g")
    (output / "RESULTS.md").write_text(
        _markdown_report(results, summary, comparison, labels), encoding="utf-8"
    )
    plot_benchmark(results, output / "benchmark.png", labels)
    save_config(cfg, output / "config.yaml")
    write_json(
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: version(name) for name in _PACKAGES},
        },
        output / "environment.json",
    )
    return results
