# Configuration

Experiments are configured in YAML. Omitted keys take their defaults, which equal
`config/default.yaml`. Unknown keys and invalid values are rejected.

## `data`

| Key | Default | Meaning |
|---|---|---|
| `dataset` | `moons` | `moons`, `circles` or `breast_cancer` |
| `n_samples` | 300 | Size of the synthetic datasets; ignored for `breast_cancer` |
| `noise` | 0.25 | Noise of the synthetic datasets |
| `test_size`, `val_size` | 0.20, 0.10 | Fractions of all samples |
| `random_state` | `null` | `null`: the run seed controls data and split. Integer: fixed data for all seeds |
| `feature_scaler` | `standard` | `standard`, `minmax` or `robust` |
| `feature_expansion` | `polynomial` | `polynomial` or `none` |
| `expansion_degree` | 3 | Degree of the polynomial expansion |
| `n_qubits` | 4 | Qubits, and features after PCA or zero padding |
| `feature_scale` | `null` | `null`: PCA outputs as they are (version 3 of the paper). Number: one factor scales all features so that their training RMS equals it |
| `extra_test_samples` | 0 | Further independent test samples; synthetic datasets only |
| `pool` | `all` | `breast_cancer` only: `all` rows, or the disjoint `tuning` (171) or `evaluation` (398) rows |

`feature_scale` has a large effect on every model that encodes features as rotation angles. It sets the
bandwidth of the quantum kernels and, with `svm_gamma: 1`, of the RBF kernel.

## `model`

| Key | Default | Meaning |
|---|---|---|
| `shots` | `null` | Quantum kernels: `null` for exact simulation, or measurements per entry |
| `feature_layers` | 2 | Repetitions of the data encoding |
| `variational_layers` | 3 | Trainable layers of the VQC |
| `vqc_encoding` | `rotation` | `rotation` (version 3 of the paper) or `ising` (release 1.0.0) |
| `hidden_dim` | 64 | Hidden units of the readout; 0 for a linear readout |
| `activation` | `relu` | `relu` or `silu` |
| `dropout` | 0.15 | Dropout in the readout |
| `kernel_type` | `zz` | Kernel used by `--model kernel`: `zz`, `angle` or `adaptive` |
| `regularization` | 1.0 | C of the SVMs and of logistic regression |
| `svm_gamma` | `scale` | RBF-SVM: `scale` or a number |
| `alignment_steps` | 100 | Optimization steps of the adaptive kernel |
| `alignment_learning_rate` | 0.05 | Learning rate of the adaptive kernel |

The adaptive kernel always learns its bandwidths by exact simulation. Networks are trained exactly;
`qml_app/noise.py` evaluates trained circuits under finite shots and gate noise.

## `training` (VQC, its ablations and the MLP)

| Key | Default | Meaning |
|---|---|---|
| `epochs` | 100 | Maximum number of epochs |
| `batch_size` | 16 | |
| `optimizer` | `adam` | `adam` or `adamw` |
| `learning_rate` | 0.001 | |
| `weight_decay` | 0.0 | |
| `gradient_clip` | 1.0 | Maximum gradient norm, or `null` |
| `patience`, `min_delta` | 10, 0.001 | Early stopping on the validation loss |
| `checkpoint_metric` | `val_accuracy` | `val_accuracy` or `val_loss` |
| `lr_scheduler` | `none` | `none` or `plateau` |
| `device` | `auto` | `auto`, `cpu`, `cuda` or `mps` (falls back to the CPU) |
| `log_interval` | 10 | Epochs between log lines |

## `evaluation` and `benchmark`

| Key | Default | Meaning |
|---|---|---|
| `evaluation.save_path` | `artifacts` | Root directory of the runs |
| `benchmark.seeds` | 1001–1006 | Seeds, one run each |
| `benchmark.models` | the five models of release 2.0.0 | Models to compare |

## The study designs, `config/study.yaml` and `config/confirmation.yaml`

| Key | Meaning |
|---|---|
| `seeds` | First and last evaluation seed |
| `datasets` | Datasets with their overrides of `config/default.yaml` |
| `tuning` | Tuning seeds, folds, and the number of candidates every arm must have |
| `arms` | Per arm a label, a model, `fixed` overrides and a `grid`. Lists are combined; `{logspace: [a, b, n]}` gives n values from 10^a to 10^b |
| `primary`, `exploratory` | Pairs [a, b]; the difference a − b is tested on every dataset |
| `equivalence_margin` | Margin of the equivalence test, as a fraction |
| `robustness`, `kernels` | Arms, shots, noise levels and feature scales of the exploratory stages |

Overrides use dotted keys such as `data.feature_scale`. `exploratory`, `robustness` and `kernels` are
optional; the confirmation run has none of them.
