# Methods as used

Settings of the runs behind [findings.md](findings.md). Unless stated otherwise they are those of the first
study. The design is
[config/study.yaml](../config/study.yaml), the reasoning is in [docs/protocol.md](../docs/protocol.md),
versions and durations are in [environment.json](../results/study/environment.json).

## Data

- **moons:** `make_moons(300, noise=0.25)`, new data for every seed. **circles:**
  `make_circles(300, noise=0.25, factor=0.5)`, new data for every seed.
- **breast_cancer:** Wisconsin diagnostic data, 569 rows, 30 features. 171 rows, drawn once with
  stratification (seed 9000), are used for tuning only. Main runs split the other 398 rows.
- **Splits:** stratified. moons and circles 210/30/60, breast_cancer 278/40/80 for training, validation
  and test.
- **Extra test samples:** 2000 per seed for moons and circles, from a separate random stream, transformed
  by the preprocessing fitted on the training split.
- **Preprocessing**, fitted on the training split: `StandardScaler`, all monomials up to degree 3 (9 for
  two inputs, 5455 for 30), PCA to four features. The PCA outputs are not standardized.
- **Feature scale s:** all four features are multiplied by s divided by their common training RMS.
  Unscaled features have an RMS of about <!--n:features/moons/rms-->2.2<!--/n--> (moons),
  <!--n:features/circles/rms-->2.3<!--/n--> (circles) and <!--n:features/breast_cancer/rms-->95.6<!--/n-->
  (breast_cancer), with typical maxima of <!--n:features/moons/maximum-->11<!--/n-->,
  <!--n:features/circles/maximum-->15<!--/n--> and <!--n:features/breast_cancer/maximum-->1992<!--/n-->.

## Models

**VQC.** Four qubits. The encoding applies RZ(xᵢ), RY(xᵢ), RX(xᵢ) to qubit i, twice. Three
`StronglyEntanglingLayers` follow, each with a general rotation per qubit and a CNOT ring of range 1, 2
and 3: 36 parameters, initialized uniformly in [0, 2π). The four values ⟨Zᵢ⟩ enter a readout
Linear(4, 64), ReLU, dropout 0.15, Linear(64, 1) with 385 parameters.

**Ablations** share the readout, the training loop and the seeds.

| Arm | In place of the trained circuit |
|---|---|
| `vqc-frozen` | the same circuit at its random initial weights |
| `vqc-classical` | Linear(4, 4), tanh, Linear(4, 4) without bias, tanh: 36 parameters, outputs in (−1, 1) |
| `mlp` | nothing |
| `vqc-linear`, `vqc-frozen-linear` | trained or frozen circuit, with Linear(4, 1) as readout |

**Training of all networks.** Binary cross-entropy on logits, Adam (β = 0.9, 0.999), batch size 16, at most
100 epochs, gradient norm clipped at 1, no weight decay, no learning-rate schedule. Training stops when the
validation loss has not improved by 0.001 for *patience* epochs. The epoch with the best validation
accuracy is kept; ties go to the lower validation loss. Gradients come from backpropagation through the
exact simulation.

**Fidelity kernels.** K(x, y) = |⟨φ(x)|φ(y)⟩|², computed from statevectors.

- *ZZ:* two repetitions of H and P(2xᵢ) on every qubit and CNOT, P(2(π − xᵢ)(π − xⱼ)), CNOT on every pair
  i < j. It equals Qiskit's `zz_feature_map` to 10⁻¹⁰ (tested).
- *Angle:* RY(xᵢ) on every qubit, so K = Π cos²((xᵢ − yᵢ)/2).
- *Adaptive ZZ:* one factor per qubit, trained on the training split by maximizing centered kernel-target
  alignment with Adam. It starts from the best of four common factors (0.03, 0.1, 0.3, 1 relative to the
  inverse RMS) and keeps the best step.

All kernel models use `SVC` from scikit-learn with the kernel precomputed. The RBF-SVM uses
K = exp(−‖x − y‖²) on scaled features, so its feature scale sets the width. Logistic regression has an L2
penalty. Every model returns a decision score, and scores of at least 0 predict class 1.

## Tuning

30 candidates per arm and dataset, five folds on each of the seeds 9001, 9002 and 9003, highest mean accuracy
on held-out data. *Edge gain* is the tuning accuracy lost without the value at the edge of a grid (grids with
at least three values). Selected values:

<!--t:tuning-->
| Dataset | Model | Selected | Tuning accuracy | At grid edge | Edge gain (pp) |
|---|---|---|---|---|---|
| Moons | Hybrid VQC | feature_scale=0.2, learning_rate=0.01, patience=30 | 91.9% |  |  |
| Moons | QSVM, tuned ZZ | feature_scale=0.05, regularization=10000 | 91.9% | regularization | 1.7 |
| Moons | QSVM, fixed ZZ | regularization=2.395 | 58.7% |  |  |
| Moons | QSVM, adaptive ZZ | alignment_steps=10, alignment_learning_rate=0.05, regularization=10000 | 89.3% | alignment_steps, regularization | 1.8 |
| Moons | QSVM, tuned angle | feature_scale=0.5, regularization=10000 | 92.6% | regularization | 1.2 |
| Moons | RBF-SVM | feature_scale=1, regularization=10 | 92.7% |  |  |
| Moons | Logistic regression | regularization=573.6 | 86.1% |  |  |
| Moons | MLP | feature_scale=2, learning_rate=0.01, patience=30 | 92.9% | feature_scale | 0.3 |
| Moons | VQC, frozen circuit | feature_scale=0.2, learning_rate=0.03, patience=30 | 87.9% | learning_rate | 1.8 |
| Moons | VQC, classical layer | feature_scale=2, learning_rate=0.01, patience=30 | 92.0% | feature_scale | 0.2 |
| Moons | VQC, unscaled features | learning_rate=0.01, patience=30, dropout=0.3 | 73.5% | dropout | 0.4 |
| Moons | VQC, linear readout | feature_scale=0.5, learning_rate=0.03, patience=30 | 91.5% | learning_rate | 0.2 |
| Moons | Frozen circuit, linear readout | feature_scale=0.1, learning_rate=0.03, patience=30 | 84.0% | feature_scale, learning_rate | 1.0 |
| Circles | Hybrid VQC | feature_scale=0.1, learning_rate=0.03, patience=30 | 80.9% | feature_scale, learning_rate | 0.2 |
| Circles | QSVM, tuned ZZ | feature_scale=0.1, regularization=1 | 81.7% | regularization | 1.0 |
| Circles | QSVM, fixed ZZ | regularization=0.2593 | 64.6% |  |  |
| Circles | QSVM, adaptive ZZ | alignment_steps=100, alignment_learning_rate=0.05, regularization=1 | 81.2% | alignment_steps, regularization | 2.1 |
| Circles | QSVM, tuned angle | feature_scale=2, regularization=1 | 81.6% | regularization | 0.2 |
| Circles | RBF-SVM | feature_scale=1, regularization=1 | 81.7% | regularization | 0.4 |
| Circles | Logistic regression | regularization=0.02593 | 67.9% |  |  |
| Circles | MLP | feature_scale=2, learning_rate=0.01, patience=30 | 82.3% | feature_scale | 0.3 |
| Circles | VQC, frozen circuit | feature_scale=0.2, learning_rate=0.03, patience=30 | 79.9% | learning_rate | 0.1 |
| Circles | VQC, classical layer | feature_scale=1, learning_rate=0.01, patience=30 | 81.5% |  |  |
| Circles | VQC, unscaled features | learning_rate=0.03, patience=30, dropout=0.15 | 72.2% |  |  |
| Circles | VQC, linear readout | feature_scale=0.5, learning_rate=0.03, patience=30 | 82.0% | learning_rate | 0.2 |
| Circles | Frozen circuit, linear readout | feature_scale=0.2, learning_rate=0.03, patience=30 | 73.3% | learning_rate | 1.8 |
| Breast cancer | Hybrid VQC | feature_scale=1, learning_rate=0.01, patience=10 | 88.1% |  |  |
| Breast cancer | QSVM, tuned ZZ | feature_scale=0.1, regularization=10000 | 88.5% | regularization | 2.7 |
| Breast cancer | QSVM, fixed ZZ | regularization=0.452 | 62.8% |  |  |
| Breast cancer | QSVM, adaptive ZZ | alignment_steps=100, alignment_learning_rate=0.05, regularization=100 | 87.5% | alignment_steps | 0.4 |
| Breast cancer | QSVM, tuned angle | feature_scale=2, regularization=10000 | 89.7% | regularization | 1.2 |
| Breast cancer | RBF-SVM | feature_scale=2, regularization=10000 | 89.7% | regularization | 0.2 |
| Breast cancer | Logistic regression | regularization=1000 | 88.7% | regularization | 0.6 |
| Breast cancer | MLP | feature_scale=1, learning_rate=0.01, patience=30 | 89.7% |  |  |
| Breast cancer | VQC, frozen circuit | feature_scale=0.2, learning_rate=0.03, patience=30 | 83.6% | learning_rate | 1.4 |
| Breast cancer | VQC, classical layer | feature_scale=1, learning_rate=0.01, patience=30 | 90.3% |  |  |
| Breast cancer | VQC, unscaled features | learning_rate=0.003, patience=10, dropout=0.15 | 62.6% |  |  |
| Breast cancer | VQC, linear readout | feature_scale=1, learning_rate=0.03, patience=30 | 87.0% | learning_rate | 3.7 |
| Breast cancer | Frozen circuit, linear readout | feature_scale=2, learning_rate=0.03, patience=10 | 76.0% | feature_scale, learning_rate | 1.2 |
<!--/t-->

## Confirmation run

The plan is [section 11 of the protocol](../docs/protocol.md#11-confirmation-run), the design
[config/confirmation.yaml](../config/confirmation.yaml). Data, tuning seeds, circuits, tests and code are those of the
first study. New are the seeds 3001–3030, 54 candidates per arm with wider grids, and up to 1000 epochs. It has
the six arms of the primary comparisons. Selected values:

<!--t:confirmation_tuning-->
| Dataset | Model | Selected | Tuning accuracy | At grid edge | Edge gain (pp) |
|---|---|---|---|---|---|
| Moons | Hybrid VQC | feature_scale=0.1, learning_rate=0.01, patience=300 | 92.4% | learning_rate, patience | 0.6 |
| Moons | QSVM, tuned ZZ | feature_scale=0.02, regularization=1e+06 | 92.4% | regularization | 0.5 |
| Moons | QSVM, fixed ZZ | regularization=1.684 | 58.7% |  |  |
| Moons | RBF-SVM | feature_scale=0.2, regularization=100000 | 92.9% |  |  |
| Moons | VQC, frozen circuit | feature_scale=0.1, learning_rate=0.01, patience=300 | 91.4% | learning_rate, patience | 1.1 |
| Moons | VQC, classical layer | feature_scale=2, learning_rate=0.01, patience=100 | 92.4% | learning_rate | 0.0 |
| Circles | Hybrid VQC | feature_scale=0.2, learning_rate=0.01, patience=100 | 81.3% | learning_rate | 0.3 |
| Circles | QSVM, tuned ZZ | feature_scale=0.1, regularization=1 | 81.7% |  |  |
| Circles | QSVM, fixed ZZ | regularization=0.3525 | 64.7% |  |  |
| Circles | RBF-SVM | feature_scale=1, regularization=0.1 | 82.3% |  |  |
| Circles | VQC, frozen circuit | feature_scale=0.2, learning_rate=0.01, patience=100 | 80.7% | learning_rate | 0.1 |
| Circles | VQC, classical layer | feature_scale=1, learning_rate=0.01, patience=30 | 81.6% | learning_rate, patience | 0.4 |
| Breast cancer | Hybrid VQC | feature_scale=0.2, learning_rate=0.03, patience=300 | 89.5% | patience | 0.2 |
| Breast cancer | QSVM, tuned ZZ | feature_scale=0.1, regularization=1e+06 | 89.3% | regularization | 0.2 |
| Breast cancer | QSVM, fixed ZZ | regularization=0.5212 | 63.4% |  |  |
| Breast cancer | RBF-SVM | feature_scale=1, regularization=100000 | 90.4% |  |  |
| Breast cancer | VQC, frozen circuit | feature_scale=0.2, learning_rate=0.03, patience=300 | 86.3% | patience | 1.4 |
| Breast cancer | VQC, classical layer | feature_scale=0.5, learning_rate=0.01, patience=100 | 90.8% | learning_rate | 0.2 |
<!--/t-->

## Statistics

As in [section 6 of the protocol](../docs/protocol.md#6-statistics), implemented in `qml_app/stats.py`.
For breast_cancer the variance of a mean over 30 splits is s²(1/30 + 80/278). The equivalence margin is 2
percentage points. Cohen's d is the mean of the paired differences divided by their standard deviation.
The Bayes accuracy is integrated numerically over the plane: at every point the class with the higher density
wins, and the density of a class is its noiseless curve blurred by the known noise.

## Shots and gate noise

- After every gate, a depolarizing channel with probability p acts on each qubit the gate touched
  (`default.mixed`). The ZZ map has 76 such places, doubled for the compute-uncompute circuit, the angle map
  4, doubled, and the VQC 60.
- The noisy kernel P(0000) of the compute-uncompute circuit is computed as Tr[ρ(x)E(y)] from one forward and
  one backward propagation per sample and agrees with the simulated full circuit to 10⁻¹² (tested). Pairs
  i < j are measured and mirrored; the diagonal is set to 1. This rule, and not the noise, causes most of the losses
  of the tuned ZZ kernel under gate noise. A follow-up outside the protocol uses the measured diagonal instead
  ([findings](findings.md#gate-noise-and-the-diagonal-of-the-kernel)).
- Finite shots draw every kernel entry from a binomial distribution and the VQC outcomes from a
  multinomial distribution, with independent random streams per seed, noise level and number of shots.
- Kernel matrices from finite shots can be indefinite. They are passed to the SVM unchanged.
- The bandwidths of the adaptive kernel are trained on exact kernels.
- moons and circles are scored on 500 extra test samples, breast_cancer on its test split.

## Kernel diagnostics

Computed on the training kernel: the largest |K(x, x) − 1|, mean and standard deviation of the
off-diagonal entries, centered kernel-target alignment, and the effective rank exp(H)/n, where H is the
entropy of the normalized eigenvalues. The effective rank is compared with that of n Haar-random
four-qubit states drawn with the same seed.

## References

Entries in [references.bib](references.bib): breast_cancer data `street1993`, centered alignment `cortes2012`,
PennyLane `bergholm2018`, PyTorch `paszke2019`, scikit-learn `pedregosa2011`, tests `nadeau2003`, `holm1979`
and `schuirmann1987`, version 3 of the paper `rasidi2025` and version 4 `rasidi2026`.

## Reproducibility

Every task is a function of the design, the frozen hyperparameters and its seed, and runs in one thread.
All main runs of both studies were repeated: <!--n:verify/identical-->1170<!--/n--> of
<!--n:verify/runs-->1170<!--/n--> runs of the first study and <!--n:confirmation/verify/identical-->540<!--/n--> of <!--n:confirmation/verify/runs-->540<!--/n--> of the
confirmation run gave identical metrics. `scripts/recompute_independently.py` does not use
the package and reproduces <!--n:independent/identical-->357<!--/n--> of
<!--n:independent/runs-->360<!--/n--> kernel runs exactly, the others to one test sample, and all primary
p-values.

These repetitions ran on the same computer. On a second platform (Linux x86-64), <!--n:supplement/platforms/svm_and_logreg/identical-->806<!--/n--> of <!--n:supplement/platforms/svm_and_logreg/runs-->810<!--/n--> runs without a
network are identical, and <!--n:supplement/platforms/networks/different-->141<!--/n--> of <!--n:supplement/platforms/networks/runs-->900<!--/n--> network runs differ ([findings](findings.md#second-platform)). Commands:

```bash
python -m qml_app.main study tune
python -m qml_app.main study main
python -m qml_app.main study robustness
python -m qml_app.main study kernels
python -m qml_app.main study verify
python -m qml_app.main study tune --design config/confirmation.yaml --output results/confirmation
python -m qml_app.main study main --design config/confirmation.yaml --output results/confirmation
python -m qml_app.main study verify --design config/confirmation.yaml --output results/confirmation
python -m qml_app.main report
```
