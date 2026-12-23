from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from qml_app.report import Results, primary_table
from qml_app.study import load_study

ROOT = Path(__file__).parents[1]


def test_independent_script_reproduces_published_runs_and_tests():
    script = runpy.run_path(str(ROOT / "scripts" / "recompute_independently.py"))
    results = ROOT / "results" / "study"
    check = script["recompute"](results, seeds=[2001])
    assert check["kernel_runs"] == 12
    assert check["largest_absolute_difference"] <= 0.0005
    table = primary_table(Results(load_study(ROOT / "config" / "study.yaml"), results))
    recomputed = [test["p_holm"] for test in check["primary_tests"]]
    assert recomputed == pytest.approx(table["p_holm"].tolist(), rel=1e-9)
