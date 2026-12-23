# Paper and code

| Paper | Code | Reference |
|---|---|---|
| Version 3, 2025 | release 1.0.0 | A. Rasidi, *Reproducible Benchmarks Reveal Instability of Quantum Kernel Methods versus Stability of Hybrid Variational Classifiers on NISQ Simulators*, [10.5281/zenodo.17644225](https://doi.org/10.5281/zenodo.17644225) |
| Version 4, 2026 | version 3.0.0 (commit `bef569c`) | A. Rasidi, *Reproducible Benchmarks Reveal Feature-Scale Sensitivity of Quantum Kernel Methods and Hybrid Variational Classifiers on NISQ Simulators*, [10.5281/zenodo.25580196](https://doi.org/10.5281/zenodo.25580196) |

Version 4 corrects and replaces version 3. This document explains what was wrong in version 3 and how the code
relates to it. What became of each of its claims is listed in [paper/findings.md](../paper/findings.md).

## 1. Correction: the QSVM kernel of release 1.0.0 was constant

The fidelity kernel is the probability of measuring `|0000>` after preparing φ(x) and undoing φ(y).
The v1 circuit returned the probabilities of all 16 outcomes, and `QuantumKernelClassifier.fit`
averaged them (`kernel_matrix.mean(axis=0)`). Probabilities sum to one, so every entry was

    K(x, y) = (1/16) · Σ p_k = 1/16 = 0.0625

for every pair of samples, including K(x, x), which must be 1. The SVM received no information about the
data and predicted a single class. On a balanced test set this gives exactly 50% accuracy, with F1 = 0.667
when it predicts class 1 and F1 = 0 when it predicts class 0. These are the two F1 values in Table 1 of
version 3.

The untouched v1 code with PennyLane 0.43.0 confirms this: `kernel_matrix` has shape (16, n, n), and all
averaged entries are 0.0625 up to rounding errors of <!--n:v1/spread-->2e-16<!--/n-->. On the six seeds of version 3 its accuracy
is <!--n:v1/accuracy-->50.0% ± 0.0%<!--/n-->, and <!--n:v1/class0-->2<!--/n--> of <!--n:v1/runs-->6<!--/n--> runs predict only class 0
([scores](../results/v1_original/kernel_scores.json)). `scripts/demonstrate_v1_kernel_bug.py` shows the bug
without the old code.

### Which F1-score a run gets

The number of training samples per class decides it, not rounding and not the computer. The old configuration
leaves 195 training samples, so one class has one sample fewer than the other. The calibrated probabilities of
`SVC(probability=True)`, which the old code thresholds at 0.5, then put every sample into that smaller class:

<!--t:supplement_constant_kernel-->
| Seed | Training samples, class 0 / 1 | Predicted class | F1, version 3 | F1, old code, macOS | F1, old code, Linux | Class 1 with other folds (of 200) | Class 1 with rounding errors (of 200) |
|---|---|---|---|---|---|---|---|
| 1001 | 98 / 97 | 1 | 0.000 | 0.667 | 0.667 | 200 | 200 |
| 1002 | 98 / 97 | 1 | 0.667 | 0.667 | 0.667 | 200 | 200 |
| 1003 | 98 / 97 | 1 | 0.000 | 0.667 | 0.667 | 200 | 200 |
| 1004 | 97 / 98 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| 1005 | 98 / 97 | 1 | 0.667 | 0.667 | 0.667 | 200 | 200 |
| 1006 | 97 / 98 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0 |
<!--/t-->

The last two columns come from [constant_kernel.py](../supplement/constant_kernel.py), which fits the same SVM to a
constant kernel. In 200 repeats per seed, neither other calibration folds nor rounding errors change the predicted
class. The Linux column comes from [old_kernel.py](../supplement/old_kernel.py), which runs the old code on a second
computer. Only the ROC-AUC, which ranks samples whose scores differ by rounding errors, varies: it lies in the range
<!--n:v1/auc-->0.44–0.55<!--/n--> on macOS and <!--n:supplement/old_kernel/auc-->0.42–0.60<!--/n--> on Linux.

**Two published values are not reproduced.** Version 3 reports F1 = 0 for seeds 1001 and 1003, but the old
configuration gives 0.667. For seed 1001, version 3 contradicts itself: the confusion matrix in its Figure 2 has all
predictions in class 1, which also means 0.667. The origin of the two published values is unknown.

### The v1 circuit was not a ZZFeatureMap

The paper described a ZZFeatureMap, but the v1 circuit applied one RY rotation per feature, followed by gates
that do not depend on the data. Such gates cancel in the fidelity, leaving

    K(x, y) = Π cos²((x_i − y_i) / 2)

This kernel is available as `kernel-angle`.

### What the corrected kernel does

Version 3 attributes the failure to a nearly uniform kernel. The corrected ZZ kernel is instead close to
that of random states: its off-diagonal entries average <!--n:kernel/moons/zz-fixed/exact/mean-->0.0702<!--/n-->
on moons with a standard deviation of <!--n:kernel/moons/zz-fixed/exact/std-->0.0714<!--/n-->, so samples look
dissimilar even to their neighbours. The features that enter the circuit have typical maxima of
<!--n:features/moons/maximum-->11<!--/n--> on moons and
<!--n:features/breast_cancer/maximum-->1992<!--/n--> on breast_cancer, and the map multiplies pairs of them
into rotation angles that wrap many times around the circle. The angles were meant for inputs in (0, 2π].

Mean accuracy of the ZZ kernel over 30 seeds at different feature scales, with C as tuned:

| Feature scale | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1 | unscaled |
|---|---|---|---|---|---|---|---|
| moons | <!--n:sweep/moons/zz-tuned/0.02-->89.6%<!--/n--> | <!--n:sweep/moons/zz-tuned/0.05-->91.5%<!--/n--> | <!--n:sweep/moons/zz-tuned/0.1-->88.5%<!--/n--> | <!--n:sweep/moons/zz-tuned/0.2-->82.4%<!--/n--> | <!--n:sweep/moons/zz-tuned/0.5-->69.9%<!--/n--> | <!--n:sweep/moons/zz-tuned/1-->63.3%<!--/n--> | <!--n:sweep/moons/zz-tuned/unscaled-->57.2%<!--/n--> |
| circles | <!--n:sweep/circles/zz-tuned/0.02-->66.1%<!--/n--> | <!--n:sweep/circles/zz-tuned/0.05-->79.9%<!--/n--> | <!--n:sweep/circles/zz-tuned/0.1-->82.1%<!--/n--> | <!--n:sweep/circles/zz-tuned/0.2-->82.0%<!--/n--> | <!--n:sweep/circles/zz-tuned/0.5-->81.0%<!--/n--> | <!--n:sweep/circles/zz-tuned/1-->77.4%<!--/n--> | <!--n:sweep/circles/zz-tuned/unscaled-->63.4%<!--/n--> |

The sweep uses test data and explains the effect. The scale of the tuned models was chosen on other seeds.

## 2. Replication on the six seeds of version 3

Moons, 300 samples, seeds 1001–1006, 60 test samples per seed, mean ± standard deviation of the accuracy.

| Model | Version 3 | Settings listed in version 3 | Settings of release 1.0.0 |
|---|---|---|---|
| VQC | 81.1% ± 5.8% | <!--n:replication/paper_protocol/vqc-->69.4% ± 8.8%<!--/n--> | <!--n:replication/v1_repository/vqc-->76.1% ± 9.0%<!--/n--> |
| QSVM, ZZFeatureMap | 50.0% ± 0.0% | <!--n:replication/paper_protocol/kernel-->51.9% ± 6.9%<!--/n--> | not run |
| QSVM, angle encoding | – | <!--n:replication/paper_protocol/kernel-angle-->79.2% ± 7.3%<!--/n--> | <!--n:replication/v1_repository/kernel-->80.0% ± 6.3%<!--/n--> |
| QSVM, adaptive ZZ | – | <!--n:replication/paper_protocol/kernel-adaptive-->84.4% ± 5.0%<!--/n--> | <!--n:replication/v1_repository/kernel-adaptive-->85.6% ± 5.3%<!--/n--> |
| RBF-SVM | above 85% | <!--n:replication/paper_protocol/svm-->85.6% ± 4.0%<!--/n--> | <!--n:replication/v1_repository/svm-->85.8% ± 4.3%<!--/n--> |

The hyperparameters listed in version 3 do not give its VQC accuracy. The unchanged code of release 1.0.0
gives <!--n:replication/v1_original/vqc-->79.7% ± 8.7%<!--/n--> on the same seeds
([results](../results/v1_original/results.json)), which suggests that the published numbers came from the
repository settings.

**A second defect of release 1.0.0.** The training loop stored `model.state_dict()` without copying it. The
stored values change with the model, so "restoring the best weights" had no effect and every VQC kept the
weights of its last epoch. In all six runs above the validation loss of the final model is that of the last
epoch. Release 2.0.0 copies the weights.

## 3. Protocol: version 3, release 1.0.0 and `default.yaml`

| Setting | Version 3 | Release 1.0.0 | `default.yaml` |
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

The study with new seeds uses the same pipeline and circuits but tunes every model; see the
[protocol](protocol.md).

### Choices version 3 leaves open

- **Preprocessing.** Polynomial degree 3 and PCA to 4 features, taken from release 1.0.0.
- **Dropout, batch size, gradient clipping, `min_delta`.** Taken from release 1.0.0.
- **Seeds.** Section 3.1 says all runs share the same data; Section 4.1 says the seed controls the
  split. The default follows Section 4.1. Set `data.random_state` to an integer for the former.
- **ZZFeatureMap entanglement.** Every pair of qubits, Qiskit's default for this map.

### Deliberate deviations

- **Simulator.** Version 3 names Qiskit Aer. Kernels are computed with PennyLane's `default.qubit`,
  and a test checks that they equal Qiskit's statevector result. The trained VQC layers are applied as one
  matrix and tested against PennyLane.
- **Labels.** Version 3 uses `predict_proba`. All models here use decision scores, because Platt-scaled
  probabilities can disagree with the SVM's predictions.

## 4. Where version 4 corrects version 3

| Problem in version 3 | Correction in version 4 |
|---|---|
| QSVM rows of Tables 1 and 2, the QSVM figures and the conclusions based on them | Section 1.1 withdraws them; Section 4 has the new results |
| The listed VQC hyperparameters do not produce the reported numbers | Section 4.2 and Appendix A |
| Mean QSVM ROC-AUC of 0.516 in Table 2, although the values in Table 1 average 0.523 | Appendix A |
| Figure 2 shows a QSVM that predicts only class 1 next to F1 = 0 | Section 4.2 and Appendix A |
| Sections 3.1 and 4.1 contradict each other about what the seed controls | Appendix A |
| No table with the results of the classical SVM | Tables 4, 5 and 6 |
| The scale of the features that enter the circuits is not mentioned | Sections 3.2.1 and 4.5 |

Its LaTeX source is in [paper/latex/](../paper/latex/main.tex), and the analyses added for it are in
[supplement/](../supplement/README.md).
