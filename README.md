# Quantum Machine Learning: Hybrid VQC vs. Quantum Kernel SVM

[![Paper](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17644225-blue)](https://doi.org/10.5281/zenodo.17644225)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-orange?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-lightblue)](https://pennylane.ai/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<p align="center">
  <img src="assets/images/qml_hero_banner.png" alt="Quantum Machine Learning" width="600">
</p>

---

## Overview

This repository benchmarks two approaches to quantum machine learning on small binary
classification tasks, over several random seeds and against a classical baseline:

- **Hybrid Variational Quantum Classifier (VQC):** a trainable quantum circuit followed by a small
  neural network, optimized end to end.
- **Quantum Kernel Support Vector Machine (QSVM):** a classical SVM on a kernel computed from
  quantum states, with a fixed or an adaptive feature map.

It is the companion code of the paper *Reproducible Benchmarks Reveal Instability of Quantum Kernel
Methods versus Stability of Hybrid Variational Classifiers on NISQ Simulators*
([Zenodo](https://doi.org/10.5281/zenodo.17644225)). All circuits are simulated without hardware
noise.

> [!IMPORTANT]
> **Correction to the published QSVM results.** The 50% QSVM accuracy in the paper was caused by a
> bug in release 1.0.0 that made every kernel entry equal to 1/16. With the bug fixed, the
> fixed ZZFeatureMap still performs near chance on this protocol, but other quantum kernels do not,
> and they score higher than the VQC. Details are in
> [docs/paper_alignment.md](docs/paper_alignment.md).

---

## Results

Moons dataset, 300 samples, noise 0.25, seeds 1001–1006. Values are mean ± sample standard
deviation of test accuracy.

| Model | Paper protocol | v1 repository settings |
|---|---|---|
| Hybrid VQC | 69.4% ± 8.8% | 76.1% ± 9.0% |
| QSVM, ZZFeatureMap | 51.9% ± 6.9% | not run |
| QSVM, angle encoding | 79.2% ± 7.3% | 80.0% ± 6.3% |
| QSVM, adaptive ZZ | 83.1% ± 3.2% | 85.0% ± 5.2% |
| Classical RBF-SVM | 85.6% ± 4.0% | 85.8% ± 4.3% |

<p align="center">
  <img src="results/paper_protocol/benchmark.png" alt="Test accuracy, F1-score and ROC-AUC of five models over six seeds" width="850">
</p>

- No quantum model has a higher mean accuracy than the classical SVM.
- The ZZFeatureMap fails because of feature scale, not because quantum kernels are unstable in
  general. Learning one bandwidth per qubit raises its accuracy from 51.9% to 83.1%.
- The VQC is sensitive to its hyperparameters and to the seed.
- Six seeds and 60 test samples per seed are a small basis. One test sample is worth 1.7 percentage
  points.

Full tables: [paper protocol](results/paper_protocol/RESULTS.md),
[v1 repository settings](results/v1_repository/RESULTS.md).

---

## Methodology & Model Architecture

<p align="center">
  <img src="assets/images/qml_architecture_diagram.png" alt="Architecture diagram" width="500">
</p>

### Data

The data is split 70/10/20 with stratification. Features are standardized, expanded to
degree-3 polynomials and reduced by PCA to one feature per qubit. All preprocessing is fitted on the
training split only.

### Hybrid Variational Quantum Classifier (VQC)

<p align="center">
  <img src="assets/images/vqc_concept.png" alt="VQC concept" width="400">
</p>

- **Encoding:** RZ, RY and RX rotations on each of 4 qubits, repeated twice.
- **Ansatz:** 3 hardware-efficient layers of trainable rotations and CNOT rings.
- **Readout:** ⟨Z⟩ of every qubit, then a 4–64–1 network with ReLU.
- **Training:** Adam, learning rate 0.001, up to 100 epochs, early stopping with patience 10.

### Quantum Kernel Support Vector Machine (QSVM)

<p align="center">
  <img src="assets/images/qsvm_concept.png" alt="QSVM concept" width="400">
</p>

The kernel is the fidelity K(x, y) = |⟨φ(x)|φ(y)⟩|², passed to an SVM with C = 1.

| `--model` | Feature map |
|---|---|
| `kernel` | ZZFeatureMap with 2 layers, tested against Qiskit's implementation |
| `kernel-angle` | One RY rotation per feature, the map the v1 code effectively used |
| `kernel-adaptive` | ZZFeatureMap with one trainable bandwidth per qubit |

The adaptive kernel implements the "adaptive quantum feature maps" proposed as future work in the
paper. It maximizes centered kernel-target alignment on the training data.

### Workflow

<p align="center">
  <img src="assets/images/qml_training_workflow.png" alt="Training workflow" width="600">
</p>

<p align="center">
  <img src="assets/images/vqc_vs_qsvm_comparison.png" alt="VQC vs QSVM" width="600">
</p>

The comparison drawing shows the SiLU readout of release 1.0.0; the default is now ReLU, as in the
paper.

---

## How To Run

### 1. Install

```bash
git clone https://github.com/rasidi3112/Quantum-Machine-Learning.git
cd Quantum-Machine-Learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

To install the exact versions behind the reported results (Python 3.12 or newer), run
`pip install -r requirements.txt` before `pip install -e .`.

### 2. Train and evaluate one model

```bash
python -m qml_app.main train    --model vqc --config config/default.yaml --seed 1001
python -m qml_app.main evaluate --model vqc --config config/default.yaml --seed 1001
```

`--model` accepts `vqc`, `kernel`, `kernel-angle`, `kernel-adaptive` and `svm`.

### 3. Reproduce the benchmark

```bash
python -m qml_app.main benchmark --output results/paper_protocol
python -m qml_app.main benchmark --config config/v1_repository.yaml --output results/v1_repository
```

Each command took about two minutes on a 2-core CPU. Repeating it on the same machine and library
versions gives identical metrics; other platforms can differ slightly.

### 4. Other scripts

```bash
python scripts/demonstrate_v1_kernel_bug.py
python scripts/export_vqc_weights.py artifacts/vqc/seed_1001/vqc_weights.pt
```

### Artifacts

Each run is saved in `artifacts/<model>/seed_<seed>/` with its configuration, trained model,
metrics, predictions, and a figure with the ROC curve and confusion matrix.

### Configuration

All options are described in [docs/configuration.md](docs/configuration.md). Simulation runs on the
CPU, or on CUDA when available. Apple's MPS backend lacks the double-precision complex numbers the
simulator needs, so `device: mps` falls back to the CPU.

---

## Project Structure

```plaintext
Quantum-Machine-Learning/
├─ config/
│  ├─ default.yaml            # protocol of the paper
│  └─ v1_repository.yaml      # settings of release 1.0.0
├─ docs/
│  ├─ configuration.md
│  └─ paper_alignment.md      # paper vs. code, and the correction
├─ qml_app/
│  ├─ main.py                 # command-line interface
│  ├─ config.py               # validated configuration
│  ├─ data.py                 # datasets, splits, preprocessing
│  ├─ qnn_layers.py           # quantum circuits
│  ├─ kernels.py              # fidelity kernels, alignment, diagnostics
│  ├─ models.py               # VQC, QSVM, classical SVM
│  ├─ training.py             # VQC training loop
│  ├─ evaluation.py           # metrics, statistics, figures
│  ├─ experiment.py           # one seeded run
│  ├─ benchmark.py            # multi-seed benchmark and report
│  └─ utils/
├─ results/                   # benchmark reports
├─ scripts/
└─ tests/
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

---

## Citation

```bibtex
@article{rasidi2025reproducible,
  author  = {Rasidi, Ahmad},
  title   = {Reproducible Benchmarks Reveal Instability of Quantum Kernel Methods versus
             Stability of Hybrid Variational Classifiers on NISQ Simulators},
  journal = {Zenodo},
  year    = {2025},
  doi     = {10.5281/zenodo.17644225}
}
```

## Contact & License

- **Author:** Ahmad Rasidi
- **Email:** rasidi.basit@gmail.com
- **GitHub:** [rasidi3112](https://github.com/rasidi3112)

Released under the [MIT License](LICENSE).
