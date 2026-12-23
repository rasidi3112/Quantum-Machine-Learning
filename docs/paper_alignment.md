# Paper and code

Reference: A. Rasidi, *Reproducible Benchmarks Reveal Instability of Quantum Kernel Methods versus
Stability of Hybrid Variational Classifiers on NISQ Simulators*, Zenodo, 2025,
[10.5281/zenodo.17644225](https://doi.org/10.5281/zenodo.17644225).

## 1. Correction: the QSVM kernel of release 1.0.0 was constant

The fidelity kernel is the probability of measuring `|0000>` after preparing φ(x) and undoing φ(y).
The v1 circuit returned the probabilities of all 16 outcomes, and `QuantumKernelClassifier.fit`
averaged them (`kernel_matrix.mean(axis=0)`). Probabilities sum to one, so every entry was

    K(x, y) = (1/16) · Σ p_k = 1/16 = 0.0625

for every pair of samples. The SVM received no information about the data and predicted a single
class. On a balanced test set this gives exactly 50% accuracy, with F1 = 0.667 when it predicts
class 1 and F1 = 0 when it predicts class 0. These are the two F1 values in Table 1 of the paper.

Running the original code with its pinned versions (PennyLane 0.43.0) and seed 1001 confirmed this:
all kernel entries were 0.0625 and all 60 test probabilities were identical.
`scripts/demonstrate_v1_kernel_bug.py` shows the effect on all six seeds.

A second difference: the v1 circuit was not a ZZFeatureMap. It applied one RY rotation per
feature, followed by gates that do not depend on the data. Such gates cancel in the fidelity, leaving

    K(x, y) = Π cos²((x_i − y_i) / 2)

This kernel is available as `kernel-angle`.

### Effect on the paper's conclusions

| Statement in the paper | Status after the correction |
|---|---|
| QSVM accuracy is 50.0% ± 0.0% | An artifact of the bug. |
| The fixed ZZFeatureMap fails on this task | Still observed (51.9% ± 6.9%), for a different reason: see below. |
| Quantum kernels are less reliable than the VQC | Not supported. The angle and adaptive kernels have higher mean accuracy than the VQC under both configurations. The difference between the angle kernel and the VQC is not significant under the v1 settings (p = 0.125). |
| The classical SVM is the strongest model | Supported for mean accuracy. |
| The classical SVM exceeds 85% on every seed | Not reproduced. It ranges from 80.0% to 91.7%. |

The paper attributes the failure to a nearly uniform kernel. The corrected ZZ kernel is instead close
to the identity matrix: its off-diagonal entries average 0.07, so samples look dissimilar even to
their neighbours. The preprocessed features reach magnitudes near 14, and the
ZZFeatureMap multiplies pairs of them into rotation angles that wrap many times around the circle.
Reducing the feature scale resolves this:

| `kernel_bandwidth` | 1.0 | 0.3 | 0.1 | 0.03 | 0.01 |
|---|---|---|---|---|---|
| Mean test accuracy | 51.9% | 72.5% | 86.4% | 84.4% | 83.1% |

This sweep was evaluated on the test sets and only explains the effect. It must not be used to choose
a bandwidth. The adaptive kernel chooses its bandwidths from training data alone.

## 2. Protocol: paper, release 1.0.0 and this release

| Setting | Paper | Release 1.0.0 | `default.yaml` |
|---|---|---|---|
| Split (train/val/test) | 210/30/60 | 195/45/60 | 210/30/60 |
| VQC encoding | RZ, RY, RX, repeated | RY, then fixed Ising gates | RZ, RY, RX, repeated |
| Hidden units, activation | 64, ReLU | 48, SiLU | 64, ReLU |
| Optimizer, learning rate | Adam, 0.001 | AdamW, 0.004 | Adam, 0.001 |
| Epochs, patience | 100, 10 | 40, 8 | 100, 10 |
| Checkpoint | best validation accuracy | lowest validation loss | best validation accuracy |
| Feature map | ZZFeatureMap, 2 layers | RY angle encoding | ZZFeatureMap, 2 layers |
| SVM C | 1.0 | 1.0 | 1.0 |
| Classical SVM baseline | yes | missing | yes |

The VQC accuracy published in the paper (81.1%) is not reproduced by the hyperparameters the paper
lists (69.4% ± 8.8%). The original v1 code, run on the same six seeds, gives 79.7% ± 8.7%, which
suggests that the published numbers were produced with the repository settings. This release gives
76.1% ± 9.0% with those settings; its random initialization and batch order differ from v1.

### Choices the paper leaves open

- **Preprocessing.** Polynomial degree 3 and PCA to 4 features, taken from release 1.0.0.
- **Dropout, batch size, gradient clipping, `min_delta`.** Taken from release 1.0.0.
- **Seeds.** Section 3.1 says all runs share the same data; Section 4.1 says the seed controls the
  split. The default follows Section 4.1. Set `data.random_state` to an integer for the former.
- **ZZFeatureMap entanglement.** Every pair of qubits, Qiskit's default for this map.

### Deliberate deviations

- **Simulator.** The paper names Qiskit Aer. Kernels are computed with PennyLane's `default.qubit`,
  and a test checks that they equal Qiskit's statevector result.
- **QSVM labels.** The paper uses `predict_proba`. This release uses the SVM decision function,
  because Platt-scaled probabilities can disagree with the SVM's predictions.

## 3. Suggested corrections for a revised paper

1. Replace the QSVM rows of Tables 1 and 2, the QSVM figures, and the conclusions based on them.
2. State the VQC hyperparameters that produced the reported numbers.
3. Table 2 lists a mean QSVM ROC-AUC of 0.516; the values in Table 1 average 0.523.
4. Figure 2 shows a QSVM predicting only class 1 and reports F1 = 0. That matrix gives F1 = 0.667.
5. Resolve the contradiction between Sections 3.1 and 4.1 about what the seed controls.
6. Report the classical SVM results in the tables.
