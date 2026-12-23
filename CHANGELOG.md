# Changelog

## 3.0.0

A study with 30 new seeds, three datasets and a protocol committed before the main runs, and a confirmation
run on 30 further seeds ([docs/protocol.md](docs/protocol.md)). Results are in [paper/findings.md](paper/findings.md).

### Fixed

- **Adaptive kernel.** Its bandwidth search started from absolute values and stalled on data with large
  features, such as breast_cancer. It now starts relative to the size of the features.
- **Finite shots.** Training and prediction kernels were sampled from the same random stream, which
  correlated their noise.
- **ROC-AUC of the VQC.** Probabilities in single precision rounded to exactly 1 and tied. Scores are now
  logits.
- **Permutation test.** It enumerated all sign patterns, which is impossible for 30 seeds.

### Added

- `study` command with resumable stages, and `report`, which rebuilds all tables, figures and numbers in the
  documents from the raw results.
- Feature scale as a setting of every model, extra test samples, and separate tuning and evaluation rows for
  breast_cancer.
- Ablations of the VQC (frozen circuit, classical layer, linear readout), an MLP and logistic regression.
- Depolarizing noise with density matrices, and kernel diagnostics that need no trained SVM.
- Nadeau–Bengio corrected t-test, Holm correction and equivalence tests.
- Literature review with verified references, and material for a revised paper in `paper/`.
- Confirmation run of the planned tests on 30 further seeds, with wider grids, longer training and a plan that was
  pushed before the run. It confirms all equivalences but not all differences of the first study.
- Scores of the unchanged v1 kernel pipeline, which explain the F1 and ROC-AUC values of the old paper.

### Changed

- The trained circuit layers are applied as one matrix, which is faster than gate by gate and tested against
  PennyLane.
- `model.kernel_regularization` is now `model.regularization`. `data.feature_scale` replaces
  `model.kernel_bandwidth`.
- Runs save `metrics.json`, `diagnostics.png` and `weights.pt` or `model.pkl` for every model.

### Removed

- Training the VQC with finite shots. Trained circuits are evaluated under shots and noise instead.

## 2.0.0

### Fixed

- **Quantum kernel.** Release 1.0.0 averaged the probabilities of all 16 measurement
  outcomes instead of reading the probability of `|0000>`. Every kernel entry was therefore
  1/16 and the QSVM could only predict one class. See `docs/paper_alignment.md`.
- `--model kernel` now uses the ZZFeatureMap described in the paper. The v1 circuit reduced
  to a plain RY angle encoding, which remains available as `kernel-angle`.
- QSVM labels come from the SVM decision function. Thresholding Platt-scaled probabilities at
  0.5 could contradict the SVM's own predictions.
- `qml_app/ __init__.py` had a leading space in its name, so it was never imported.
- `evaluate` uses the configuration saved with the run instead of the current YAML file.

### Added

- `benchmark` command: several seeds and models, confidence intervals, exact paired tests, plots.
- Classical RBF-SVM baseline (`--model svm`), reported in the paper but missing from the code.
- Adaptive ZZ kernel trained by kernel-target alignment (`--model kernel-adaptive`).
- Kernel diagnostics, and an error when a kernel does not depend on the data.
- `config/v1_repository.yaml` with the settings of release 1.0.0.
- Test suite, including a cross-check of the ZZ kernel against Qiskit, and a CI workflow.

### Changed

- `config/default.yaml` follows Section 3 of the paper: 70/10/20 split, 64 hidden units, ReLU,
  Adam with learning rate 0.001, 100 epochs, patience 10.
- Kernel matrices are computed from statevectors, N + M circuit runs instead of N x M.
- Runs are stored in `artifacts/<model>/seed_<seed>/`.
- Configuration errors such as misspelled keys are rejected.

### Removed

- `generate_boxplots.py`, which contained typed-in results. `benchmark` plots measured ones.
- `artifacts/kernel/*.py`; `artifacts/vqc/convert_pt_to_json.py` moved to
  `scripts/export_vqc_weights.py`.
- `evaluation_metrics.png` from the README, because its scores were illustrative.
- Options `use_complex_device`, `roc_curve_points`, `confusion_matrix` and `report_average`,
  which were broken or had no effect.
