"""How similar are neighbouring samples under the ZZ kernel if the features are not scaled?

For every training sample, the script finds the nearest other training sample (Euclidean distance of the four
features) and reports the kernel entry of the two. "all" is the mean over all pairs.

Usage: python neighbours.py <repository>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
from common import DATASETS, RESULTS  # noqa: E402
from qml_app.config import DataConfig  # noqa: E402
from qml_app.data import prepare_data  # noqa: E402
from qml_app.kernels import FidelityKernel  # noqa: E402

kernel = FidelityKernel("zz", 4, 2)
rows = []
for dataset in DATASETS:
    pool = "evaluation" if dataset == "breast_cancer" else "all"
    for seed in range(2001, 2031):
        x = prepare_data(DataConfig(dataset=dataset, pool=pool), seed).train.features
        matrix, distance = kernel.matrix(x), cdist(x, x)
        np.fill_diagonal(distance, np.inf)
        nearest = matrix[np.arange(len(x)), distance.argmin(axis=1)]
        rows.append({"dataset": dataset, "seed": seed, "nearest": nearest.mean(), "all": matrix[np.triu_indices(len(x), 1)].mean()})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "neighbours.csv", index=False)
print(table.groupby("dataset", sort=False)[["nearest", "all"]].mean().round(4))
