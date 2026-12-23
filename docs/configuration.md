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

## `model`

| Key | Default | Meaning |
|---|---|---|
| `shots` | `null` | `null`: exact simulation. Integer: measurements per circuit |
| `feature_layers` | 2 | Repetitions of the data encoding |
| `variational_layers` | 3 | Trainable layers of the VQC |
| `vqc_encoding` | `rotation` | `rotation` (paper) or `ising` (release 1.0.0) |
| `hidden_dim` | 64 | Hidden units of the VQC readout |
| `activation` | `relu` | `relu` or `silu` |
| `dropout` | 0.15 | Dropout in the VQC readout |
| `kernel_type` | `zz` | Kernel used by `--model kernel`: `zz`, `angle` or `adaptive` |
| `kernel_bandwidth` | 1.0 | Factor applied to the features; the adaptive kernel learns its own |
| `kernel_regularization` | 1.0 | C of the quantum and classical SVMs |
| `alignment_steps` | 100 | Optimization steps of the adaptive kernel |
| `alignment_learning_rate` | 0.05 | Learning rate of the adaptive kernel |

With finite `shots` the VQC uses the parameter-shift rule, which is much slower than exact
simulation. The adaptive kernel always learns its bandwidths by exact simulation.

## `training` (VQC only)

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
| `benchmark.models` | all five | Models to compare |
