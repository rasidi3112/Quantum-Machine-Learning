# Changelog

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
