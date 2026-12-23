"""Mean kernel entries within and between classes for the matrices of Fig. 2 (moons, seed 2001).

Usage: python class_similarity.py <repository>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))
from common import RESULTS  # noqa: E402
from qml_app.config import DataConfig  # noqa: E402
from qml_app.data import prepare_data  # noqa: E402
from qml_app.kernels import FidelityKernel, v1_kernel  # noqa: E402

scale = yaml.safe_load((REPO / "results/confirmation/tuned.yaml").read_text())["moons"]["zz-tuned"]["data.feature_scale"]
kernel = FidelityKernel("zz", 4, 2)
rows = []
for name, value in (("version 3", None), ("unscaled", None), ("tuned", scale)):
    train = prepare_data(DataConfig(feature_scale=value), 2001).train
    matrix = v1_kernel(train.features) if name == "version 3" else kernel.matrix(train.features)
    same = train.labels[:, None] == train.labels[None]
    off = ~np.eye(len(matrix), dtype=bool)
    rows.append({"kernel": name, "scale": value, "within": matrix[same & off].mean(), "between": matrix[~same].mean(),
                 "low": np.quantile(matrix[off], 0.05), "high": np.quantile(matrix[off], 0.95)})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "class_similarity.csv", index=False)
print(table.round(3).to_string(index=False))
