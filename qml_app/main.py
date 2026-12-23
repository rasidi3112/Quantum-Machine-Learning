"""Command-line interface: ``python -m qml_app.main --help``."""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from qml_app.benchmark import run_benchmark
from qml_app.evaluation import METRICS, summarize
from qml_app.experiment import (
    MODEL_LABELS,
    evaluate_run,
    model_labels,
    run_directory,
    train_run,
    validate_model_name,
)
from qml_app.report import Results, build_report
from qml_app.study import load_study, run_stage
from qml_app.utils.config_utils import load_config

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Hybrid VQC vs. quantum kernel SVM benchmark."
)
console = Console()

ModelOption = Annotated[
    str, typer.Option("--model", "-m", help=f"One of: {', '.join(MODEL_LABELS)}.")
]
ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML configuration.")
]
SeedOption = Annotated[int, typer.Option("--seed", "-s", help="Global random seed.")]

DEFAULT_CONFIG = Path("config/default.yaml")


def _check_model(name: str) -> str:
    try:
        return validate_model_name(name)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


@app.command()
def train(
    model: ModelOption = "vqc", config: ConfigOption = DEFAULT_CONFIG, seed: SeedOption = 1001
) -> None:
    """Train one model and save its artifacts."""
    model = _check_model(model)
    cfg = load_config(config)
    elapsed, _ = train_run(model, cfg, seed)
    console.print(f"Trained {model} in {elapsed:.1f} s. Saved to {run_directory(cfg, model, seed)}")


@app.command()
def evaluate(
    model: ModelOption = "vqc", config: ConfigOption = DEFAULT_CONFIG, seed: SeedOption = 1001
) -> None:
    """Evaluate a trained model on its held-out test set."""
    model = _check_model(model)
    try:
        metrics = evaluate_run(model, load_config(config), seed)
    except FileNotFoundError as error:
        raise typer.BadParameter(f"{error} Run 'train' first.") from error
    for name, value in metrics.items():
        console.print(f"{METRICS[name]:<9} {value:.4f}")


@app.command()
def benchmark(
    config: ConfigOption = DEFAULT_CONFIG,
    output: Annotated[Path, typer.Option("--output", "-o", help="Report directory.")] = Path(
        "results"
    ),
    models: Annotated[
        str | None, typer.Option("--models", help="Comma-separated subset of models.")
    ] = None,
) -> None:
    """Run all models on all seeds and write tables, statistics and figures."""
    cfg = load_config(config)
    if models:
        names = [_check_model(name.strip()) for name in models.split(",")]
        cfg = replace(cfg, benchmark=replace(cfg.benchmark, models=names))
    results = run_benchmark(cfg, output)

    table = Table(title=f"Mean ± std over {len(cfg.benchmark.seeds)} seeds")
    table.add_column("Model")
    for title in METRICS.values():
        table.add_column(title, justify="right")
    labels = model_labels(cfg)
    for name, group in summarize(results).groupby("model", sort=False):
        cells = [f"{row.mean:.3f} ± {row.std:.3f}" for row in group.itertuples(index=False)]
        table.add_row(labels[name], *cells)
    console.print(table)
    console.print(f"Report written to {output}")


class Stage(StrEnum):
    tune = "tune"
    main = "main"
    robustness = "robustness"
    kernels = "kernels"
    verify = "verify"


@app.command()
def study(
    stage: Annotated[Stage, typer.Argument(help="Stage to run; finished tasks are skipped.")],
    design: Annotated[
        Path, typer.Option("--design", exists=True, dir_okay=False, help="Study design.")
    ] = Path("config/study.yaml"),
    output: Annotated[Path, typer.Option("--output", "-o", help="Result directory.")] = Path(
        "results/study"
    ),
    workers: Annotated[int, typer.Option("--workers", "-j", min=1, help="Processes.")] = 6,
) -> None:
    """Run one stage of the v3 study (docs/protocol.md). Interrupted stages resume."""
    run_stage(stage.value, load_study(design), output, workers)


@app.command()
def report(
    design: Annotated[
        Path, typer.Option("--design", exists=True, dir_okay=False, help="Study design.")
    ] = Path("config/study.yaml"),
    output: Annotated[Path, typer.Option("--output", "-o", help="Result directory.")] = Path(
        "results/study"
    ),
    paper: Annotated[Path, typer.Option("--paper", help="Directory for tables and figures.")] = (
        Path("paper")
    ),
    confirmation: Annotated[
        Path, typer.Option("--confirmation", help="Confirmation run; skipped if missing.")
    ] = Path("results/confirmation"),
    supplement: Annotated[
        Path, typer.Option("--supplement", help="Results of the supplement; skipped if missing.")
    ] = Path("supplement/results"),
) -> None:
    """Rebuild all tables, figures and document numbers from the raw results."""
    second = None
    if confirmation.exists():
        second = Results(load_study(design.with_name("confirmation.yaml")), confirmation)
    added = supplement if supplement.exists() else None
    build_report(load_study(design), output, paper, Path(), second, added)
    console.print(f"Tables and figures written to {paper}")


if __name__ == "__main__":
    app()
