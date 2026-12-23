"""Does a kernel SVM lose accuracy under gate noise because of the noise or because of the diagonal?

The robustness stage of the first study sets the diagonal of every noisy training kernel to 1.
Depolarizing noise shrinks the other entries, so this diagonal acts like a ridge term. The script
repeats all kernel runs of that stage in pairs: with the diagonal set to 1 (as in the study, same
random numbers) and with the diagonal that the noisy circuit returns.

The density matrices are computed by noisy_states.c, which agrees with the PennyLane simulation of the
repository to 1e-12 (option --check). A C compiler (gcc) is needed.

Usage: python noisy_diagonal.py <repository> [--check]
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from qml_app.data import prepare_data  # noqa: E402
from qml_app.kernels import FidelityKernel, mirror_pairs, sample_kernel  # noqa: E402
from qml_app.study import load_study  # noqa: E402
from qml_app.utils.config_utils import override  # noqa: E402

LIBRARY = Path(tempfile.gettempdir()) / "noisy_states.so"
ARMS = {"zz-tuned": 1, "angle": 0}
FIELDS = ["dataset", "arm", "seed", "noise", "shots", "diagonal", "mean_diagonal", "smallest_eigenvalue"]


def density_matrices(zz: int, x: np.ndarray, p: float, before: bool) -> np.ndarray:
    library = ctypes.CDLL(str(LIBRARY))
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty((len(x), 256), dtype=np.complex128)
    library.states(
        ctypes.c_int(zz), ctypes.c_long(len(x)), x.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(2),
        ctypes.c_double(p), ctypes.c_int(before), out.ctypes.data_as(ctypes.c_void_p),
    )
    return out


def noisy_kernels(zz: int, train: np.ndarray, test: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """P(0000) of the noisy compute-uncompute circuit, diagonal included."""
    effects = density_matrices(zz, train, p, before=True).conj().T
    return tuple((density_matrices(zz, x, p, before=False) @ effects).real.clip(0, 1) for x in (train, test))


def task(dataset: str, arm: str, seed: int) -> list[dict]:
    study = load_study(REPO / "config/study.yaml")
    params = yaml.safe_load((REPO / "results/study/tuned.yaml").read_text())[dataset][arm]
    cfg = study.config(dataset, arm, params, pool="evaluation")
    if cfg.data.extra_test_samples:
        cfg = override(cfg, {"data.extra_test_samples": study.robustness.extra_test_samples})
    splits = prepare_data(cfg.data, seed)
    train, test = splits.train, splits.scoring
    tuned_c = cfg.model.regularization
    rows = []
    for level, p in enumerate(study.robustness.noise):
        exact_train, exact_test = noisy_kernels(ARMS[arm], train.features, test.features, p)
        for shots in study.robustness.shots:
            rng = np.random.default_rng([seed, level, shots or 0])
            unit, test_kernel, diagonal = mirror_pairs(exact_train), exact_test, np.diag(exact_train)
            if shots is not None:
                unit = mirror_pairs(sample_kernel(unit, shots, rng))
                test_kernel = sample_kernel(test_kernel, shots, rng)
                diagonal = np.random.default_rng([seed, level, shots, 1]).binomial(shots, diagonal) / shots
            measured = unit.copy()
            np.fill_diagonal(measured, diagonal)
            for name, matrix in (("set to 1", unit), ("measured", measured)):
                row = dict(zip(FIELDS, (dataset, arm, seed, p, shots or "exact", name, diagonal.mean(),
                                        np.linalg.eigvalsh(matrix)[0])))
                for c in sorted({float(tuned_c), 1.0, 10.0, 100.0}):
                    svc = SVC(kernel="precomputed", C=c).fit(matrix, train.labels)
                    accuracy = float(((svc.decision_function(test_kernel) >= 0) == test.labels).mean())
                    row[f"C={c:g}"] = accuracy
                    if c == tuned_c:
                        row["accuracy"] = accuracy
                rows.append(row)
    return rows


def check() -> None:
    """Largest difference between noisy_states.c and the PennyLane simulation of the repository."""
    from qml_app.noise import noisy_kernels as reference

    rng, worst = np.random.default_rng(0), 0.0
    for name, zz in (("zz", 1), ("angle", 0)):
        kernel = FidelityKernel(name, 4, 2)
        for p in (0.0, 0.001, 0.01, 0.03):
            train, test = rng.normal(size=(12, 4)), rng.normal(size=(9, 4))
            expected, found = reference(kernel, train, test, p), noisy_kernels(zz, train, test, p)
            worst = max(worst, abs(mirror_pairs(found[0]) - expected[0]).max(), abs(found[1] - expected[1]).max())
    print(f"largest difference between the two simulations: {worst:.1e}")


if __name__ == "__main__":
    source = HERE / "noisy_states.c"
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", source, "-o", LIBRARY, "-lm"], check=True)
    if "--check" in sys.argv:
        check()
        sys.exit()
    keys = list(product(("moons", "circles", "breast_cancer"), ARMS, range(2001, 2031)))
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = pd.DataFrame(row for rows in pool.map(task, *zip(*keys, strict=True)) for row in rows)
    grid = sorted(c for c in results if c.startswith("C="))
    results[[*FIELDS, "accuracy", *grid]].to_csv(HERE / "results/noisy_diagonal.csv", index=False)
    means = results.groupby(["dataset", "arm", "noise", "shots", "diagonal"]).accuracy.mean().unstack("diagonal")
    print((100 * means).round(1).to_string())
