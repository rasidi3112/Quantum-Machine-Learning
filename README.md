# Quantum Machine Learning: Hybrid VQC vs. Quantum Kernel SVM

[![Paper](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25580196-blue)](https://doi.org/10.5281/zenodo.25580196)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-orange?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-lightblue)](https://pennylane.ai/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<p align="center">
  <img src="assets/images/qml_hero_banner.png" alt="Quantum Machine Learning" width="600">
</p>

---

## Overview

This repository benchmarks two quantum machine learning models on small binary classification tasks, against
classical models with the same tuning budget:

- **Hybrid Variational Quantum Classifier (VQC):** a trainable quantum circuit and a small neural network.
- **Quantum Kernel Support Vector Machine (QSVM):** an SVM on a kernel computed from quantum states.

It is the companion code of *Reproducible Benchmarks Reveal Feature-Scale Sensitivity of Quantum Kernel Methods and
Hybrid Variational Classifiers on NISQ Simulators* ([version 4](https://doi.org/10.5281/zenodo.25580196), code release 3.0.0).

> [!IMPORTANT]
> **Version 4 corrects and replaces [version 3](https://doi.org/10.5281/zenodo.17644225).** The 50% QSVM accuracy
> in version 3 was caused by a bug in release 1.0.0 that made every kernel entry equal to 1/16. The corrected ZZ
> kernel still fails on this pipeline, because its features are far too large for the circuit. On moons and circles,
> a tuned feature scale makes it match the VQC and vary no more between seeds. The conclusion that quantum kernels
> are unstable is withdrawn. See [docs/paper_alignment.md](docs/paper_alignment.md).

---

## Results

Test accuracy in percent, mean ± standard deviation over 30 new seeds. Every model had 30 tuning candidates on
separate seeds, and the [protocol](docs/protocol.md) was fixed before these runs. A
[confirmation run](docs/protocol.md#11-confirmation-run) (blue in the figure) repeated the planned tests on 30
further seeds with wider grids and longer training. Its plan was on GitHub before it started.

<!--t:summary-->
| Model | Moons | Circles | Breast cancer |
|---|---|---|---|
| QSVM, fixed ZZ | 58.5 ± 1.9 | 63.7 ± 2.1 | 62.6 ± 0.6 |
| QSVM, tuned ZZ | 91.5 ± 1.3 | 82.1 ± 0.9 | 93.8 ± 2.7 |
| QSVM, adaptive ZZ | 90.0 ± 1.9 | 81.9 ± 0.9 | 90.8 ± 3.5 |
| QSVM, tuned angle | 92.5 ± 1.0 | 81.9 ± 1.1 | 94.1 ± 2.2 |
| Hybrid VQC | 90.6 ± 2.7 | 80.6 ± 1.5 | 92.8 ± 2.4 |
| RBF-SVM | 92.7 ± 0.8 | 82.3 ± 1.0 | 93.2 ± 2.6 |
| MLP | 92.8 ± 1.8 | 81.8 ± 1.8 | 94.8 ± 2.6 |
| Logistic regression | 86.2 ± 0.7 | 66.6 ± 3.7 | 95.3 ± 1.9 |
<!--/t-->

<p align="center">
  <img src="paper/figures/confirmation.png" alt="Six planned accuracy differences in both studies" width="850">
</p>

- **The ZZFeatureMap fails because of the feature scale**, to which it is unusually sensitive. Tuning the scale
  adds <!--n:confirmation/diff/moons/zz-tuned/zz-fixed-->+33.2 pp<!--/n--> on moons. The VQC needs it as well (<!--n:diff/moons/vqc/vqc-raw-->+18.1 pp<!--/n-->).
- **Neither the VQC nor the tuned ZZ kernel is significantly better than the RBF-SVM.** Both are within 2 pp of it
  on moons and circles. The VQC is slightly worse on circles (<!--n:confirmation/diff/circles/vqc/rbf-->-1.3 pp<!--/n-->). breast_cancer can only reveal large
  differences, because its splits share samples.
- **Training the circuit helps a little on moons** (<!--n:confirmation/diff/moons/vqc/vqc-frozen-->+1.8 pp<!--/n--> over a frozen random circuit). On circles a benefit is
  not robust: it loses its significance on a second platform. A classical layer of the same size does as well.
- **Finite shots can be costly, moderate gate noise alone is not** (exploratory). 1024 shots per kernel entry change the tuned ZZ kernel by
  <!--n:noise/moons/zz-tuned/0/1024/change-->-8.8 pp<!--/n--> on moons and <!--n:noise/circles/zz-tuned/0/1024/change-->-0.1 pp<!--/n--> on circles, gate noise of up to 1% alone by at most about <!--n:supplement/noise/largest/zz-tuned/measured-->0.5 pp<!--/n-->.
- **On a second platform (Linux)**, <!--n:supplement/platforms/svm_and_logreg/identical-->806<!--/n--> of <!--n:supplement/platforms/svm_and_logreg/runs-->810<!--/n--> runs without a network, <!--n:supplement/platforms/networks/identical-->759<!--/n--> of <!--n:supplement/platforms/networks/runs-->900<!--/n--> network runs and <!--n:supplement/platforms/tests/same-->33<!--/n--> of <!--n:supplement/platforms/tests-->36<!--/n--> conclusions are the same.

Noise, diagnostics, negative results and limitations are in [paper/findings.md](paper/findings.md).

---

## Methodology & Model Architecture

<p align="center">
  <img src="assets/images/qml_architecture_diagram.png" alt="Architecture diagram" width="500">
</p>

### Data

Features are standardized, expanded to degree-3 polynomials and reduced by PCA to one feature per qubit, all
fitted on the training split. One *feature scale* then multiplies all of them. It is tuned for every model.

### Hybrid Variational Quantum Classifier (VQC)

<p align="center">
  <img src="assets/images/vqc_concept.png" alt="VQC concept" width="400">
</p>

- **Encoding:** RZ, RY and RX rotations on each of 4 qubits, repeated twice.
- **Ansatz:** 3 layers of trainable rotations and CNOT rings, 36 parameters.
- **Readout:** ⟨Z⟩ of every qubit, then a 4–64–1 network with ReLU.
- **Ablations:** a frozen random circuit, a classical layer with 36 parameters, or no layer (`mlp`).

### Quantum Kernel Support Vector Machine (QSVM)

<p align="center">
  <img src="assets/images/qsvm_concept.png" alt="QSVM concept" width="400">
</p>

The kernel is the fidelity K(x, y) = |⟨φ(x)|φ(y)⟩|², passed to an SVM. `kernel` uses the ZZFeatureMap with 2
layers, `kernel-angle` one RY rotation per feature, and `kernel-adaptive` the ZZFeatureMap with one trained
bandwidth per qubit.

### Workflow

<p align="center">
  <img src="assets/images/qml_training_workflow.png" alt="Training workflow" width="600">
  <img src="assets/images/vqc_vs_qsvm_comparison.png" alt="VQC vs QSVM" width="600">
</p>

The second drawing shows the SiLU readout of release 1.0.0; the default is ReLU.

---

## How To Run

### 1. Install

```bash
git clone https://github.com/rasidi3112/Quantum-Machine-Learning.git && cd Quantum-Machine-Learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # exact versions (Python 3.12+): pip install -r requirements.txt first
```

### 2. Train and evaluate one model

```bash
python -m qml_app.main train    --model vqc --seed 1001
python -m qml_app.main evaluate --model vqc --seed 1001
```

`--model` accepts `vqc`, `vqc-frozen`, `vqc-classical`, `mlp`, `kernel`, `kernel-angle`, `kernel-adaptive`, `svm`
and `logreg`. All options are described in [docs/configuration.md](docs/configuration.md).

### 3. Rebuild the tables and figures

```bash
python -m qml_app.main report
```

This uses the results in `results/` and `supplement/` and also fills in the numbers on this page.

### 4. Repeat the study

```bash
python -m qml_app.main study tune          # then: main, robustness, kernels, verify
python -m qml_app.main study tune --design config/confirmation.yaml --output results/confirmation
python -m qml_app.main benchmark --output results/paper_protocol
```

Interrupted stages resume. The two studies took <!--n:environment/hours-->1.2<!--/n--> and <!--n:confirmation/environment/hours-->1.3<!--/n--> hours with six processes on an Apple M1.
`benchmark` repeats version 3 on its six seeds. `scripts/` holds the v1 bug, an independent check and an export.

---

## Project Structure

```plaintext
Quantum-Machine-Learning/
├─ config/        # default.yaml (version 3), v1_repository.yaml, study.yaml, confirmation.yaml
├─ docs/          # protocol, configuration, correction of version 3
├─ paper/         # version 4 (PDF, LaTeX), findings, methods, related work, tables, figures
├─ qml_app/       # package: data, circuits, kernels, models, study, report
├─ results/       # raw results of both studies and of the replication
├─ scripts/
├─ supplement/    # published supplement of version 4: later analyses and a second platform
└─ tests/
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

---

## Citation

```bibtex
@article{rasidi2026reproducible,
  author  = {Rasidi, Ahmad},
  title   = {Reproducible Benchmarks Reveal Feature-Scale Sensitivity of Quantum Kernel Methods
             and Hybrid Variational Classifiers on NISQ Simulators},
  journal = {Zenodo},
  year    = {2026}, note = {Version 4},
  doi     = {10.5281/zenodo.25580196}
}
```

## Contact & License

- **Author:** Ahmad Rasidi ([rasidi3112](https://github.com/rasidi3112))
- **Email:** rasidi.basit@gmail.com

The code is under the [MIT License](LICENSE). The paper and its supplement were published under CC BY 4.0.
