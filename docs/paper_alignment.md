# Paper and code

Reference: A. Rasidi, *Reproducible Benchmarks Reveal Instability of Quantum Kernel Methods versus
Stability of Hybrid Variational Classifiers on NISQ Simulators*, Zenodo, 2025,
[10.5281/zenodo.17644225](https://doi.org/10.5281/zenodo.17644225).

What became of each claim of the paper is listed in [paper/findings.md](../paper/findings.md).

## 1. Correction: the QSVM kernel of release 1.0.0 was constant

The fidelity kernel is the probability of measuring `|0000>` after preparing φ(x) and undoing φ(y).
The v1 circuit returned the probabilities of all 16 outcomes, and `QuantumKernelClassifier.fit`
averaged them (`kernel_matrix.mean(axis=0)`). Probabilities sum to one, so every entry was

    K(x, y) = (1/16) · Σ p_k = 1/16 = 0.0625

for every pair of samples, including K(x, x), which must be 1. The SVM received no information about the
data and predicted a single class. On a balanced test set this gives exactly 50% accuracy, with F1 = 0.667
when it predicts class 1 and F1 = 0 when it predicts class 0. These are the two F1 values in Table 1 of the
paper.

The untouched v1 code with PennyLane 0.43.0 confirms this: `kernel_matrix` has shape (16, n, n), and all
averaged entries are 0.0625 up to rounding errors of <!--n:v1/spread-->2e-16<!--/n-->. On the six seeds of the paper its accuracy
is <!--n:v1/accuracy-->50.0% ± 0.0%<!--/n-->. Rounding decides the rest: <!--n:v1/class0-->2<!--/n--> of <!--n:v1/runs-->6<!--/n--> runs predict only
class 0 (F1 = 0), the others only class 1 (F1 = 0.667), and the ROC-AUC lies in the range <!--n:v1/auc-->0.44–0.55<!--/n-->
([scores](../results/v1_original/kernel_scores.json)). This is the "bimodal" pattern of Table 1. Which run gets
which value depends on the machine and the library versions. `scripts/demonstrate_v1_kernel_bug.py` shows
the bug without the old code.

A second difference: the v1 circuit was not a ZZFeatureMap. It applied one RY rotation per
feature, followed by gates that do not depend on the data. Such gates cancel in the fidelity, leaving

    K(x, y) = Π cos²((x_i − y_i) / 2)

This kernel is available as `kernel-angle`.

### What the corrected kernel does

The paper attributes the failure to a nearly uniform kernel. The corrected ZZ kernel is instead close to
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

## 2. Replication on the six seeds of the paper

Moons, 300 samples, seeds 1001–1006, 60 test samples per seed, mean ± standard deviation of the accuracy.

| Model | Paper | Settings listed in the paper | Settings of release 1.0.0 |
|---|---|---|---|
| VQC | 81.1% ± 5.8% | <!--n:replication/paper_protocol/vqc-->69.4% ± 8.8%<!--/n--> | <!--n:replication/v1_repository/vqc-->76.1% ± 9.0%<!--/n--> |
| QSVM, ZZFeatureMap | 50.0% ± 0.0% | <!--n:replication/paper_protocol/kernel-->51.9% ± 6.9%<!--/n--> | not run |
| QSVM, angle encoding | – | <!--n:replication/paper_protocol/kernel-angle-->79.2% ± 7.3%<!--/n--> | <!--n:replication/v1_repository/kernel-->80.0% ± 6.3%<!--/n--> |
| QSVM, adaptive ZZ | – | <!--n:replication/paper_protocol/kernel-adaptive-->84.4% ± 5.0%<!--/n--> | <!--n:replication/v1_repository/kernel-adaptive-->85.6% ± 5.3%<!--/n--> |
| RBF-SVM | above 85% | <!--n:replication/paper_protocol/svm-->85.6% ± 4.0%<!--/n--> | <!--n:replication/v1_repository/svm-->85.8% ± 4.3%<!--/n--> |

The hyperparameters listed in the paper do not give its VQC accuracy. The unchanged code of release 1.0.0
gives <!--n:replication/v1_original/vqc-->79.7% ± 8.7%<!--/n--> on the same seeds
([results](../results/v1_original/results.json)), which suggests that the published numbers came from the
repository settings.

**A second defect of release 1.0.0.** The training loop stored `model.state_dict()` without copying it. The
stored values change with the model, so "restoring the best weights" had no effect and every VQC kept the
weights of its last epoch. In all six runs above the validation loss of the final model is that of the last
epoch. Release 2.0.0 copies the weights.

## 3. Protocol: paper, release 1.0.0 and `default.yaml`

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

The study with new seeds uses the same pipeline and circuits but tunes every model; see the
[protocol](protocol.md).

### Choices the paper leaves open

- **Preprocessing.** Polynomial degree 3 and PCA to 4 features, taken from release 1.0.0.
- **Dropout, batch size, gradient clipping, `min_delta`.** Taken from release 1.0.0.
- **Seeds.** Section 3.1 says all runs share the same data; Section 4.1 says the seed controls the
  split. The default follows Section 4.1. Set `data.random_state` to an integer for the former.
- **ZZFeatureMap entanglement.** Every pair of qubits, Qiskit's default for this map.

### Deliberate deviations

- **Simulator.** The paper names Qiskit Aer. Kernels are computed with PennyLane's `default.qubit`,
  and a test checks that they equal Qiskit's statevector result. The trained VQC layers are applied as one
  matrix and tested against PennyLane.
- **Labels.** The paper uses `predict_proba`. All models here use decision scores, because Platt-scaled
  probabilities can disagree with the SVM's predictions.

## 4. Suggested corrections for a revised paper

1. Replace the QSVM rows of Tables 1 and 2, the QSVM figures, and the conclusions based on them.
2. State the VQC hyperparameters that produced the reported numbers.
3. Table 2 lists a mean QSVM ROC-AUC of 0.516; the values in Table 1 average 0.523.
4. Figure 2 shows a QSVM predicting only class 1 and reports F1 = 0. That matrix gives F1 = 0.667.
5. Resolve the contradiction between Sections 3.1 and 4.1 about what the seed controls.
6. Report the classical SVM results in the tables.
7. Report the scale of the features that enter the circuits, and tune it for every model.
