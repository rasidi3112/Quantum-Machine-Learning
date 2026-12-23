"""Run the unchanged kernel classifier of the old code (commit 56728a6) for the six seeds of version 3.

Only the seed of the configuration file is changed, as version 3 describes. One seed takes about three minutes.

Usage: python old_kernel.py <checkout of commit 56728a6>
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from common import RESULTS

warnings.filterwarnings("ignore")
OLD = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(OLD))
from qml_app.config import DataConfig  # noqa: E402
from qml_app.data import QuantumDataModule  # noqa: E402
from qml_app.models import QuantumKernelClassifier  # noqa: E402
from qml_app.utils.seed import set_global_seed  # noqa: E402

config = yaml.safe_load((OLD / "config/default.yaml").read_text())
model = config["model"]
rows = []
for seed in range(1001, 1007):
    set_global_seed(seed)
    fields = {k: v for k, v in config["data"].items() if k in DataConfig.__dataclass_fields__}
    data = QuantumDataModule(DataConfig(**fields | {"random_state": seed}))
    data.prepare_data()
    x_train, y_train, _, _, x_test, y_test = data.get_numpy_splits()
    svm = QuantumKernelClassifier(
        n_qubits=config["data"]["n_qubits"],
        feature_layers=model["feature_layers"],
        shots=model["shots"],
        c_regularization=model["kernel_regularization"],
    )
    svm.fit(x_train, y_train)
    probability = svm.predict_proba(x_test)[:, 1]
    predicted = (probability >= 0.5).astype(int)
    counts = np.bincount(y_train)
    rows.append(
        {
            "seed": seed,
            "training_class_0": counts[0],
            "training_class_1": counts[1],
            "probability_of_class_1": round(float(probability.mean()), 6),
            "accuracy": accuracy_score(y_test, predicted),
            "f1": round(f1_score(y_test, predicted), 3),
            "roc_auc": round(roc_auc_score(y_test, probability), 3),
        }
    )
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "old_kernel_linux.csv", index=False)
