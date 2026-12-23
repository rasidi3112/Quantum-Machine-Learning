"""How close is the tuned ZZ kernel to a Gaussian kernel?

Compares the training kernels of the confirmation run with exp(-(x-y)^T M (x-y)), where M is the metric of
the second-order expansion of the ZZ kernel at the origin (see kernel_width.py).

Usage: python gaussian_limit.py <repository>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
from common import RESULTS  # noqa: E402
from kernel_width import metric  # noqa: E402
from qml_app.data import prepare_data  # noqa: E402
from qml_app.kernels import FidelityKernel  # noqa: E402
from qml_app.study import load_study  # noqa: E402

study = load_study(REPO / "config/confirmation.yaml")
tuned = yaml.safe_load((REPO / "results/confirmation/tuned.yaml").read_text())
kernel, form = FidelityKernel("zz", 4, 2), metric(2)
rows = []
for dataset in ("moons", "circles", "breast_cancer"):
    params = tuned[dataset]["zz-tuned"]
    cfg = study.config(dataset, "zz-tuned", params, pool="evaluation")
    for seed in study.seeds:
        x = prepare_data(cfg.data, seed).train.features
        step = x[:, None] - x[None]
        upper = np.triu_indices(len(x), 1)
        exact = kernel.matrix(x)[upper]
        gaussian = np.exp(-np.einsum("ijk,kl,ijl->ij", step, form, step))[upper]
        rows.append({"dataset": dataset, "scale": params["data.feature_scale"], "seed": seed,
                     "mean_difference": np.abs(exact - gaussian).mean(), "correlation": np.corrcoef(exact, gaussian)[0, 1]})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "gaussian_limit.csv", index=False)
print(table.groupby(["dataset", "scale"])[["mean_difference", "correlation"]].mean().round(3))
