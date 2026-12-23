# Findings

Material for a revised paper. All results are filled in from the result files by
`python -m qml_app.main report`. Only settings and quotations are typed. Source files are named in brackets.

**How to read it.** Accuracy is test accuracy, the mean over 30 seeds. Differences are in percentage points
(pp) with a 95% confidence interval. *Primary* results belong to the 18 planned tests, and their p-values
are corrected by Holm's method. *Exploratory* results have uncorrected p-values and are not confirmed.
"Equivalent" means that the difference lies within ±2 pp (two one-sided tests, p < 0.05, not corrected for
multiplicity). "Undecided" means neither a significant difference nor equivalence. Intervals for
breast_cancer are wide because its splits share samples.

**Two studies.** The *first study* (seeds 2001–2030) has 13 arms and all analyses. The *confirmation run* (seeds
3001–3030) repeats its 18 planned tests with wider grids and up to 1000 epochs. Its plan was on GitHub before
it started ([protocol](../docs/protocol.md#11-confirmation-run)). Where the two disagree, the confirmation run
decides; this rule was part of the plan. Exploratory results are from the first study only.

## Overview

Accuracy in percent, mean ± standard deviation [tables/main_results.csv]:

<!--t:accuracy-->
| Model | Moons | Circles | Breast cancer |
|---|---|---|---|
| Hybrid VQC | 90.6 ± 2.7 | 80.6 ± 1.5 | 92.8 ± 2.4 |
| QSVM, tuned ZZ | 91.5 ± 1.3 | 82.1 ± 0.9 | 93.8 ± 2.7 |
| QSVM, fixed ZZ | 58.5 ± 1.9 | 63.7 ± 2.1 | 62.6 ± 0.6 |
| QSVM, adaptive ZZ | 90.0 ± 1.9 | 81.9 ± 0.9 | 90.8 ± 3.5 |
| QSVM, tuned angle | 92.5 ± 1.0 | 81.9 ± 1.1 | 94.1 ± 2.2 |
| RBF-SVM | 92.7 ± 0.8 | 82.3 ± 1.0 | 93.2 ± 2.6 |
| Logistic regression | 86.2 ± 0.7 | 66.6 ± 3.7 | 95.3 ± 1.9 |
| MLP | 92.8 ± 1.8 | 81.8 ± 1.8 | 94.8 ± 2.6 |
| VQC, frozen circuit | 87.1 ± 3.5 | 80.0 ± 2.1 | 89.0 ± 5.7 |
| VQC, classical layer | 91.5 ± 3.7 | 81.5 ± 1.9 | 94.7 ± 2.9 |
| VQC, unscaled features | 72.5 ± 4.1 | 72.6 ± 2.1 | 62.0 ± 1.7 |
| VQC, linear readout | 91.5 ± 2.1 | 81.5 ± 1.9 | 92.8 ± 2.4 |
| Frozen circuit, linear readout | 80.8 ± 4.7 | 73.4 ± 4.3 | 82.0 ± 6.0 |
<!--/t-->

The optimal classifier reaches <!--n:bayes/moons-->94.3%<!--/n--> on moons and
<!--n:bayes/circles-->83.4%<!--/n--> on circles, so the best models are close to the ceiling.

Primary comparisons [tables/primary_comparisons.csv, figures/primary_comparisons.pdf]:

<!--t:primary-->
| Comparison | Dataset | Difference (pp) | 95% CI | d | p | p (Holm) | p (equivalence) | Result |
|---|---|---|---|---|---|---|---|---|
| QSVM, tuned ZZ − QSVM, fixed ZZ | Moons | +33.0 | +32.2 to +33.8 | +14.97 | < 0.001 | < 0.001 | 1.000 | QSVM, tuned ZZ better |
| QSVM, tuned ZZ − QSVM, fixed ZZ | Circles | +18.4 | +17.7 to +19.2 | +9.25 | < 0.001 | < 0.001 | 1.000 | QSVM, tuned ZZ better |
| QSVM, tuned ZZ − QSVM, fixed ZZ | Breast cancer | +31.2 | +28.1 to +34.4 | +11.54 | < 0.001 | < 0.001 | 1.000 | QSVM, tuned ZZ better |
| QSVM, tuned ZZ − RBF-SVM | Moons | -1.2 | -1.5 to -0.8 | -1.27 | < 0.001 | < 0.001 | < 0.001 | RBF-SVM better, within margin |
| QSVM, tuned ZZ − RBF-SVM | Circles | -0.2 | -0.3 to +0.0 | -0.32 | 0.088 | 0.792 | < 0.001 | equivalent |
| QSVM, tuned ZZ − RBF-SVM | Breast cancer | +0.6 | -3.1 to +4.3 | +0.20 | 0.731 | 1.000 | 0.226 | undecided |
| Hybrid VQC − RBF-SVM | Moons | -2.1 | -3.1 to -1.1 | -0.77 | < 0.001 | 0.003 | 0.572 | RBF-SVM better |
| Hybrid VQC − RBF-SVM | Circles | -1.6 | -2.2 to -1.1 | -1.10 | < 0.001 | < 0.001 | 0.085 | RBF-SVM better |
| Hybrid VQC − RBF-SVM | Breast cancer | -0.4 | -4.1 to +3.4 | -0.12 | 0.839 | 1.000 | 0.190 | undecided |
| Hybrid VQC − QSVM, tuned ZZ | Moons | -0.9 | -2.0 to +0.2 | -0.30 | 0.117 | 0.936 | 0.029 | equivalent |
| Hybrid VQC − QSVM, tuned ZZ | Circles | -1.5 | -2.0 to -0.9 | -0.97 | < 0.001 | < 0.001 | 0.032 | QSVM, tuned ZZ better, within margin |
| Hybrid VQC − QSVM, tuned ZZ | Breast cancer | -1.0 | -5.5 to +3.5 | -0.26 | 0.651 | 1.000 | 0.326 | undecided |
| Hybrid VQC − VQC, frozen circuit | Moons | +3.5 | +2.0 to +5.0 | +0.85 | < 0.001 | < 0.001 | 0.971 | Hybrid VQC better |
| Hybrid VQC − VQC, frozen circuit | Circles | +0.6 | -0.2 to +1.4 | +0.29 | 0.118 | 0.936 | < 0.001 | equivalent |
| Hybrid VQC − VQC, frozen circuit | Breast cancer | +3.8 | -2.7 to +10.4 | +0.68 | 0.239 | 1.000 | 0.715 | undecided |
| Hybrid VQC − VQC, classical layer | Moons | -0.9 | -2.1 to +0.4 | -0.26 | 0.168 | 1.000 | 0.034 | equivalent |
| Hybrid VQC − VQC, classical layer | Circles | -0.9 | -1.6 to -0.2 | -0.47 | 0.016 | 0.162 | 0.001 | equivalent |
| Hybrid VQC − VQC, classical layer | Breast cancer | -1.8 | -5.6 to +2.0 | -0.56 | 0.332 | 1.000 | 0.465 | undecided |
<!--/t-->

### Confirmation run

The confirmation run confirmed <!--n:confirmation/claims/differs/confirmed-->5<!--/n--> of the <!--n:confirmation/claims/differs-->8<!--/n--> significant differences and
<!--n:confirmation/claims/equivalent/confirmed-->7<!--/n--> of the <!--n:confirmation/claims/equivalent-->7<!--/n--> equivalences of the first study. The differences that were not
confirmed are now within ±2 pp [tables/confirmation.csv, figures/confirmation.pdf]:

<!--t:confirmation-->
| Comparison | Dataset | First study (pp) | Confirmation (pp) | 95% CI | p (Holm) | p (equivalence) | Confirmed |
|---|---|---|---|---|---|---|---|
| QSVM, tuned ZZ − QSVM, fixed ZZ | Moons | +33.0, QSVM, tuned ZZ better | +33.2, QSVM, tuned ZZ better | +32.4 to +34.0 | < 0.001 | 1.000 | yes |
| QSVM, tuned ZZ − QSVM, fixed ZZ | Circles | +18.4, QSVM, tuned ZZ better | +17.7, QSVM, tuned ZZ better | +16.7 to +18.7 | < 0.001 | 1.000 | yes |
| QSVM, tuned ZZ − QSVM, fixed ZZ | Breast cancer | +31.2, QSVM, tuned ZZ better | +32.0, QSVM, tuned ZZ better | +28.7 to +35.4 | < 0.001 | 1.000 | yes |
| QSVM, tuned ZZ − RBF-SVM | Moons | -1.2, RBF-SVM better, within margin | -0.2, equivalent | -0.4 to +0.0 | 0.956 | < 0.001 | partly |
| QSVM, tuned ZZ − RBF-SVM | Circles | -0.2, equivalent | -0.6, RBF-SVM better, within margin | -1.0 to -0.3 | 0.012 | < 0.001 | yes |
| QSVM, tuned ZZ − RBF-SVM | Breast cancer | +0.6, undecided | +0.9, undecided | -3.0 to +4.8 | 1.000 | 0.279 | nothing to confirm |
| Hybrid VQC − RBF-SVM | Moons | -2.1, RBF-SVM better | -0.5, equivalent | -1.3 to +0.3 | 1.000 | < 0.001 | no |
| Hybrid VQC − RBF-SVM | Circles | -1.6, RBF-SVM better | -1.3, RBF-SVM better, within margin | -1.7 to -0.9 | < 0.001 | < 0.001 | yes |
| Hybrid VQC − RBF-SVM | Breast cancer | -0.4, undecided | +1.0, undecided | -2.7 to +4.7 | 1.000 | 0.285 | nothing to confirm |
| Hybrid VQC − QSVM, tuned ZZ | Moons | -0.9, equivalent | -0.3, equivalent | -1.1 to +0.5 | 1.000 | < 0.001 | yes |
| Hybrid VQC − QSVM, tuned ZZ | Circles | -1.5, QSVM, tuned ZZ better, within margin | -0.7, equivalent | -1.2 to -0.1 | 0.142 | < 0.001 | partly |
| Hybrid VQC − QSVM, tuned ZZ | Breast cancer | -1.0, undecided | +0.1, undecided | -3.6 to +3.8 | 1.000 | 0.148 | nothing to confirm |
| Hybrid VQC − VQC, frozen circuit | Moons | +3.5, Hybrid VQC better | +1.8, Hybrid VQC better | +0.7 to +2.9 | 0.024 | 0.380 | yes |
| Hybrid VQC − VQC, frozen circuit | Circles | +0.6, equivalent | +1.1, Hybrid VQC better, within margin | +0.5 to +1.6 | 0.007 | < 0.001 | yes |
| Hybrid VQC − VQC, frozen circuit | Breast cancer | +3.8, undecided | +2.0, undecided | -2.5 to +6.5 | 1.000 | 0.500 | nothing to confirm |
| Hybrid VQC − VQC, classical layer | Moons | -0.9, equivalent | -1.0, equivalent | -1.7 to -0.3 | 0.060 | 0.003 | yes |
| Hybrid VQC − VQC, classical layer | Circles | -0.9, equivalent | +0.3, equivalent | -0.4 to +1.0 | 1.000 | < 0.001 | yes |
| Hybrid VQC − VQC, classical layer | Breast cancer | -1.8, undecided | -1.0, undecided | -3.5 to +1.6 | 1.000 | 0.202 | nothing to confirm |
<!--/t-->

Accuracy in the confirmation run [tables/confirmation_main_results.csv]:

<!--t:confirmation_accuracy-->
| Model | Moons | Circles | Breast cancer |
|---|---|---|---|
| Hybrid VQC | 91.7 ± 2.1 | 81.0 ± 1.3 | 94.1 ± 2.6 |
| QSVM, tuned ZZ | 92.0 ± 1.2 | 81.7 ± 1.0 | 94.0 ± 2.5 |
| QSVM, fixed ZZ | 58.8 ± 1.9 | 64.0 ± 2.4 | 62.0 ± 1.3 |
| RBF-SVM | 92.2 ± 1.3 | 82.3 ± 0.8 | 93.1 ± 3.0 |
| VQC, frozen circuit | 89.8 ± 2.7 | 80.0 ± 2.0 | 92.1 ± 3.4 |
| VQC, classical layer | 92.7 ± 1.7 | 80.8 ± 1.6 | 95.0 ± 1.7 |
<!--/t-->

## RQ1. Feature scale or feature map?

**The scale is the cause, and this map is unusually sensitive to it.**

- *Primary, confirmed.* Tuning the common scale of the features raises the ZZ kernel by <!--n:diff/moons/zz-tuned/zz-fixed-->+33.0 pp<!--/n-->
  (CI <!--n:diff/moons/zz-tuned/zz-fixed/ci-->+32.2 to +33.8<!--/n-->) on moons, <!--n:diff/circles/zz-tuned/zz-fixed-->+18.4 pp<!--/n-->
  (<!--n:diff/circles/zz-tuned/zz-fixed/ci-->+17.7 to +19.2<!--/n-->) on circles and <!--n:diff/breast_cancer/zz-tuned/zz-fixed-->+31.2 pp<!--/n-->
  (<!--n:diff/breast_cancer/zz-tuned/zz-fixed/ci-->+28.1 to +34.4<!--/n-->) on breast_cancer, all with p <!--n:diff/moons/zz-tuned/zz-fixed/holm-->< 0.001<!--/n-->. The
  confirmation run gives <!--n:confirmation/diff/moons/zz-tuned/zz-fixed-->+33.2 pp<!--/n-->, <!--n:confirmation/diff/circles/zz-tuned/zz-fixed-->+17.7 pp<!--/n--> and
  <!--n:confirmation/diff/breast_cancer/zz-tuned/zz-fixed-->+32.0 pp<!--/n-->. Both models had the same number of candidates, so this is not an effect of
  tuning effort.
- *Primary.* What remains after tuning is small where it can be measured. The tuned ZZ kernel is within 2 pp of the
  RBF-SVM on moons and circles in both studies. Its deficit on moons in the first study
  (<!--n:diff/moons/zz-tuned/rbf-->-1.2 pp<!--/n-->, p <!--n:diff/moons/zz-tuned/rbf/holm-->< 0.001<!--/n-->) was not confirmed: in the confirmation run, which
  allows C up to 10⁶, it is <!--n:confirmation/diff/moons/zz-tuned/rbf-->-0.2 pp<!--/n--> (<!--n:confirmation/diff/moons/zz-tuned/rbf/ci-->-0.4 to +0.0<!--/n-->). On circles the confirmation run finds a small deficit
  (<!--n:confirmation/diff/circles/zz-tuned/rbf-->-0.6 pp<!--/n-->, p = <!--n:confirmation/diff/circles/zz-tuned/rbf/holm-->0.012<!--/n-->) where the first study found none.
  breast_cancer is undecided in both.
- *Exploratory.* The map is not innocent. On the same unscaled features of moons the ZZ kernel reaches
  <!--n:sweep/moons/zz-tuned/unscaled-->57.2%<!--/n-->, but the angle kernel
  <!--n:sweep/moons/angle/unscaled-->82.8%<!--/n--> and the RBF kernel
  <!--n:sweep/moons/rbf/unscaled-->91.0%<!--/n-->. Over the sweep the ZZ kernel is best at scale
  <!--n:sweep/moons/zz-tuned/best-->0.05<!--/n--> on moons and <!--n:sweep/circles/zz-tuned/best-->0.1<!--/n--> on
  circles, the angle kernel at <!--n:sweep/moons/angle/best-->0.5<!--/n--> and
  <!--n:sweep/circles/angle/best-->1<!--/n-->, about ten times higher. The pair terms (π − xᵢ)(π − xⱼ) explain
  this: at small scales the ZZ kernel is that much narrower than the angle kernel (tested; theory in Tekeli
  2026). On breast_cancer, where
  unscaled features reach about <!--n:features/breast_cancer/maximum-->1992<!--/n-->, all kernels fail without
  scaling [tables/scale_sweep.csv, figures/scale_sweep.pdf].
- *Exploratory.* The product map without entanglement does at least as well as the tuned ZZ map:
  <!--n:diff/moons/angle/zz-tuned-->+1.0 pp<!--/n--> on moons, <!--n:diff/circles/angle/zz-tuned-->-0.2 pp<!--/n--> on circles,
  <!--n:diff/breast_cancer/angle/zz-tuned-->+0.3 pp<!--/n--> on breast_cancer. Training one bandwidth per qubit by
  kernel-target alignment does not improve on one tuned scale
  (<!--n:diff/moons/zz-adaptive/zz-tuned-->-1.5 pp<!--/n-->, <!--n:diff/circles/zz-adaptive/zz-tuned-->-0.2 pp<!--/n-->,
  <!--n:diff/breast_cancer/zz-adaptive/zz-tuned-->-3.0 pp<!--/n-->) [tables/exploratory_comparisons.csv].

## RQ2. VQC, QSVM and classical models with equal tuning budgets

**Neither the VQC nor the tuned ZZ kernel is significantly better than the RBF-SVM on any dataset, in either
study. The VQC is slightly worse on circles.**

- *Primary.* VQC against RBF-SVM. On circles the VQC is worse in both studies: <!--n:diff/circles/vqc/rbf-->-1.6 pp<!--/n-->, then
  <!--n:confirmation/diff/circles/vqc/rbf-->-1.3 pp<!--/n--> (<!--n:confirmation/diff/circles/vqc/rbf/ci-->-1.7 to -0.9<!--/n-->, p <!--n:confirmation/diff/circles/vqc/rbf/holm-->< 0.001<!--/n-->). On moons its deficit of
  <!--n:diff/moons/vqc/rbf-->-2.1 pp<!--/n--> (p = <!--n:diff/moons/vqc/rbf/holm-->0.003<!--/n-->) was not confirmed: in the confirmation run, with
  longer training and wider grids, it is <!--n:confirmation/diff/moons/vqc/rbf-->-0.5 pp<!--/n--> (<!--n:confirmation/diff/moons/vqc/rbf/ci-->-1.3 to +0.3<!--/n-->), which is equivalent. breast_cancer is undecided in both
  (<!--n:diff/breast_cancer/vqc/rbf-->-0.4 pp<!--/n--> and <!--n:confirmation/diff/breast_cancer/vqc/rbf-->+1.0 pp<!--/n-->).
- *Primary.* VQC against tuned ZZ kernel. The two are equivalent on moons in both studies (<!--n:diff/moons/vqc/zz-tuned-->-0.9 pp<!--/n--> and
  <!--n:confirmation/diff/moons/vqc/zz-tuned-->-0.3 pp<!--/n-->). On circles the kernel was better in the first study (<!--n:diff/circles/vqc/zz-tuned-->-1.5 pp<!--/n-->), but the
  confirmation run finds equivalence (<!--n:confirmation/diff/circles/vqc/zz-tuned-->-0.7 pp<!--/n-->, p = <!--n:confirmation/diff/circles/vqc/zz-tuned/holm-->0.142<!--/n-->). breast_cancer is
  undecided.
- *Exploratory.* The VQC needs a tuned feature scale, too. It is better than a VQC on unscaled features by
  <!--n:diff/moons/vqc/vqc-raw-->+18.1 pp<!--/n-->, <!--n:diff/circles/vqc/vqc-raw-->+8.1 pp<!--/n--> and
  <!--n:diff/breast_cancer/vqc/vqc-raw-->+30.9 pp<!--/n--> (moons, circles, breast_cancer),
  although the other hyperparameters of the latter were tuned.
- *Exploratory.* A small MLP trained in the same way is at least as good as the VQC:
  <!--n:diff/moons/vqc/mlp-->-2.2 pp<!--/n--> on moons, <!--n:diff/circles/vqc/mlp-->-1.2 pp<!--/n--> on circles,
  <!--n:diff/breast_cancer/vqc/mlp-->-2.0 pp<!--/n--> on breast_cancer (VQC minus MLP). On breast_cancer logistic
  regression has the highest mean of all models (<!--n:main/breast_cancer/logreg/accuracy-->95.3%<!--/n-->).
- *Exploratory.* The MLP minus the RBF-SVM is within the margin on moons
  (<!--n:diff/moons/mlp/rbf-->+0.1 pp<!--/n-->) and circles (<!--n:diff/circles/mlp/rbf-->-0.4 pp<!--/n-->) and undecided on
  breast_cancer (<!--n:diff/breast_cancer/mlp/rbf-->+1.6 pp<!--/n-->). Logistic regression, which is linear in the four PCA
  features, is far behind the RBF-SVM on moons (<!--n:diff/moons/logreg/rbf-->-6.5 pp<!--/n-->) and circles
  (<!--n:diff/circles/logreg/rbf-->-15.6 pp<!--/n-->), but not on breast_cancer (<!--n:diff/breast_cancer/logreg/rbf-->+2.1 pp<!--/n-->,
  undecided).

## RQ3. Quantum layer or classical readout?

**Training the circuit helps a little, but a classical layer of the same size does as well. Nothing points to a
specifically quantum contribution.**

- *Primary, confirmed at half the size.* On moons training the circuit adds <!--n:diff/moons/vqc/vqc-frozen-->+3.5 pp<!--/n--> over the same
  circuit frozen at random weights in the first study, but <!--n:confirmation/diff/moons/vqc/vqc-frozen-->+1.8 pp<!--/n-->
  (<!--n:confirmation/diff/moons/vqc/vqc-frozen/ci-->+0.7 to +2.9<!--/n-->, p = <!--n:confirmation/diff/moons/vqc/vqc-frozen/holm-->0.024<!--/n-->) in the confirmation run. The first
  value was inflated, because at most 100 epochs with a patience of 30 were too few for the frozen circuit: on
  the same tuning data, longer training and wider grids raise it from <!--n:tuned/moons/vqc-frozen/accuracy-->87.9%<!--/n--> to <!--n:confirmation/tuned/moons/vqc-frozen/accuracy-->91.4%<!--/n-->, but the trained circuit only
  from <!--n:tuned/moons/vqc/accuracy-->91.9%<!--/n--> to <!--n:confirmation/tuned/moons/vqc/accuracy-->92.4%<!--/n-->. The benefit could shrink further (see Limitations).
- *Primary.* On circles the first study found equivalence (<!--n:diff/circles/vqc/vqc-frozen-->+0.6 pp<!--/n-->). The confirmation run confirms
  that the difference is below 2 pp and finds a small benefit (<!--n:confirmation/diff/circles/vqc/vqc-frozen-->+1.1 pp<!--/n-->,
  p = <!--n:confirmation/diff/circles/vqc/vqc-frozen/holm-->0.007<!--/n-->). breast_cancer is undecided in both.
- *Primary, confirmed.* A classical layer with the same 36 parameters is equivalent to the circuit on moons
  (<!--n:diff/moons/vqc/vqc-classical-->-0.9 pp<!--/n--> and <!--n:confirmation/diff/moons/vqc/vqc-classical-->-1.0 pp<!--/n-->) and circles (<!--n:diff/circles/vqc/vqc-classical-->-0.9 pp<!--/n--> and
  <!--n:confirmation/diff/circles/vqc/vqc-classical-->+0.3 pp<!--/n-->), and undecided on breast_cancer.
- *Exploratory.* With a linear readout the circuit has to do the work, and training it is worth
  <!--n:diff/moons/vqc-linear/vqc-frozen-linear-->+10.7 pp<!--/n-->,
  <!--n:diff/circles/vqc-linear/vqc-frozen-linear-->+8.1 pp<!--/n--> and
  <!--n:diff/breast_cancer/vqc-linear/vqc-frozen-linear-->+10.8 pp<!--/n-->. The trained VQC with a linear readout is
  as good as the VQC with 64 hidden units (<!--n:diff/moons/vqc/vqc-linear-->-0.9 pp<!--/n-->,
  <!--n:diff/circles/vqc/vqc-linear-->-0.8 pp<!--/n-->, <!--n:diff/breast_cancer/vqc/vqc-linear-->+0.0 pp<!--/n-->). The
  classical readout can therefore replace much of what training the circuit achieves, and the other way
  round.

## RQ4. Finite shots and gate noise

**It depends on the dataset and on C. The settings that are best in exact simulation can be the most
fragile.** All of this is exploratory [tables/robustness.csv, tables/robustness_by_c.csv,
figures/robustness.pdf].

Mean accuracy in percent. "Noise" is the depolarizing probability per gate and qubit.

<!--t:robustness-->
| Dataset | Model | Exact | 1024 shots | 128 shots | Noise 0.1% | Noise 1% | Noise 1%, 1024 shots |
|---|---|---|---|---|---|---|---|
| Moons | Hybrid VQC | 90.4 | 88.3 | 83.6 | 90.2 | 88.0 | 85.8 |
| Moons | QSVM, fixed ZZ | 58.7 | 58.7 | 56.9 | 59.0 | 58.9 | 57.4 |
| Moons | QSVM, tuned ZZ | 91.2 | 82.4 | 80.5 | 87.5 | 85.2 | 83.7 |
| Moons | QSVM, adaptive ZZ | 89.7 | 82.3 | 81.9 | 85.3 | 84.7 | 83.8 |
| Moons | QSVM, tuned angle | 92.4 | 82.1 | 81.6 | 91.8 | 88.2 | 81.5 |
| Circles | Hybrid VQC | 80.3 | 79.0 | 71.8 | 80.0 | 70.5 | 69.6 |
| Circles | QSVM, fixed ZZ | 63.7 | 63.5 | 63.5 | 63.6 | 62.8 | 62.8 |
| Circles | QSVM, tuned ZZ | 81.6 | 81.5 | 80.9 | 81.6 | 81.4 | 81.2 |
| Circles | QSVM, adaptive ZZ | 81.5 | 81.4 | 80.8 | 81.5 | 81.6 | 81.3 |
| Circles | QSVM, tuned angle | 81.8 | 81.7 | 81.6 | 81.8 | 81.7 | 81.7 |
| Breast cancer | Hybrid VQC | 92.8 | 91.2 | 86.8 | 92.8 | 81.5 | 81.5 |
| Breast cancer | QSVM, fixed ZZ | 62.6 | 62.5 | 62.4 | 62.4 | 62.5 | 62.5 |
| Breast cancer | QSVM, tuned ZZ | 93.8 | 86.1 | 82.2 | 88.9 | 83.7 | 83.5 |
| Breast cancer | QSVM, adaptive ZZ | 90.8 | 86.5 | 86.0 | 91.2 | 87.0 | 87.2 |
| Breast cancer | QSVM, tuned angle | 94.1 | 89.7 | 87.4 | 94.1 | 93.2 | 87.4 |
<!--/t-->

Kernels and VQC are not ranked against each other. The kernel SVMs are refitted on noisy kernels and use the
given number of shots for *every pair* of samples; the VQC is trained without noise and uses them once per
test sample.

- **Shots, kernels.** With 1024 shots the tuned ZZ kernel changes by
  <!--n:noise/moons/zz-tuned/0/1024/change-->-8.8 pp<!--/n--> on moons and <!--n:noise/breast_cancer/zz-tuned/0/1024/change-->-7.7 pp<!--/n--> on
  breast_cancer, the angle kernel by <!--n:noise/moons/angle/0/1024/change-->-10.3 pp<!--/n--> and
  <!--n:noise/breast_cancer/angle/0/1024/change-->-4.4 pp<!--/n-->. On circles both stay the same
  (<!--n:noise/circles/zz-tuned/0/1024/change-->-0.1 pp<!--/n--> and <!--n:noise/circles/angle/0/1024/change-->-0.1 pp<!--/n-->).
- **The loss comes with a large C.** Tuning on exact kernels chose C = <!--n:tuned/moons/zz-tuned/regularization-->10,000<!--/n--> on moons,
  <!--n:tuned/breast_cancer/zz-tuned/regularization-->10,000<!--/n--> on breast_cancer and
  <!--n:tuned/circles/zz-tuned/regularization-->1<!--/n--> on circles for the ZZ kernel, and the same values for the angle
  kernel. At C = 1 the ZZ kernel on moons does not suffer from 1024 shots
  (<!--n:by_c/moons/zz-tuned/exact/1-->85.2%<!--/n--> exact, <!--n:by_c/moons/zz-tuned/1024/1-->85.3%<!--/n--> with shots), but it is less
  accurate to begin with. At C = 10 it reaches <!--n:by_c/moons/zz-tuned/1024/10-->85.6%<!--/n--> with shots, more than at the
  tuned value (<!--n:by_c/moons/zz-tuned/1024/10000-->82.4%<!--/n-->) and still well below the exact
  <!--n:noise/moons/zz-tuned/0/exact-->91.2%<!--/n-->. A likely mechanism is that a small feature scale puts the information into
  small differences between kernel entries, and a large C fits their shot noise. The confirmation run selected an
  even larger C on moons (<!--n:confirmation/tuned/moons/zz-tuned/regularization-->1e+06<!--/n-->) and breast_cancer
  (<!--n:confirmation/tuned/breast_cancer/zz-tuned/regularization-->1e+06<!--/n-->); those kernels were not tested with shots.
- **Shots, VQC.** 1024 shots per prediction change it by <!--n:noise/moons/vqc/0/1024/change-->-2.1 pp<!--/n-->,
  <!--n:noise/circles/vqc/0/1024/change-->-1.4 pp<!--/n--> and <!--n:noise/breast_cancer/vqc/0/1024/change-->-1.6 pp<!--/n--> (moons, circles,
  breast_cancer), 128 shots by <!--n:noise/moons/vqc/0/128/change-->-6.8 pp<!--/n-->, <!--n:noise/circles/vqc/0/128/change-->-8.5 pp<!--/n--> and
  <!--n:noise/breast_cancer/vqc/0/128/change-->-6.1 pp<!--/n-->.
- **Gate noise** at p = 0.1% changes the tuned ZZ kernel by <!--n:noise/moons/zz-tuned/0.001/exact/change-->-3.7 pp<!--/n--> on
  moons, <!--n:noise/circles/zz-tuned/0.001/exact/change-->-0.0 pp<!--/n--> on circles and
  <!--n:noise/breast_cancer/zz-tuned/0.001/exact/change-->-4.9 pp<!--/n--> on breast_cancer, and hardly affects the VQC. At
  p = 3% the VQC breaks down (<!--n:noise/circles/vqc/0.03/exact-->55.3%<!--/n--> on circles,
  <!--n:noise/breast_cancer/vqc/0.03/exact-->44.3%<!--/n--> on breast_cancer, below the majority class).
- The shallow angle map with 4 noise locations per encoding is more robust to gate noise than the ZZ map
  with 76: <!--n:noise/breast_cancer/angle/0.01/exact/change-->-0.9 pp<!--/n--> against
  <!--n:noise/breast_cancer/zz-tuned/0.01/exact/change-->-10.2 pp<!--/n--> on breast_cancer at p = 1%.
- With finite shots, accuracy is not monotonic in the gate noise. On moons at 1024 shots the ZZ kernel has
  <!--n:noise/moons/zz-tuned/0/1024-->82.4%<!--/n-->, <!--n:noise/moons/zz-tuned/0.001/1024-->77.7%<!--/n--> and
  <!--n:noise/moons/zz-tuned/0.01/1024-->83.7%<!--/n--> at p = 0, 0.1% and 1%. We did not investigate why.

## RQ5. Can diagnostics tell the kernels apart before training?

**Yes for the three known kinds, no as a prediction of accuracy.** All of this is exploratory.

- The rule fixed in advance gave the right verdict for <!--n:verdict/correct-->1350<!--/n--> of
  <!--n:verdict/total-->1350<!--/n--> kernels: *constant* for the v1 kernel, *near-identity* for the unscaled ZZ kernel
  and *healthy* for the tuned kernels, on all datasets, exact and with 1024 and 128 shots
  [tables/kernel_diagnostics.csv, figures/kernel_diagnostics.pdf]. The kinds are far apart, so this is an easy
  test.
- The mean of the kernel entries is not enough. It is <!--n:kernel/moons/v1-bug/exact/mean-->0.0625<!--/n--> for the
  bug, the same as for random states (1/16), and <!--n:kernel/moons/zz-fixed/exact/mean-->0.0702<!--/n--> for the
  unscaled ZZ kernel on moons. The old paper read such values as a nearly uniform kernel. The diagonal
  (error <!--n:kernel/moons/v1-bug/exact/diagonal_error-->0.938<!--/n--> for the bug, 0 for the others) and the
  spread of the entries (0 against <!--n:kernel/moons/zz-fixed/exact/std-->0.0714<!--/n-->) separate the two. One
  circuit K(x, x) would have exposed the bug.
- *Healthy* does not mean accurate (post hoc). Over the scale sweep, kernels called healthy range from
  <!--n:verdict/circles/healthy/range-->50.0–84.2%<!--/n--> on circles, because kernels whose features are scaled too
  small pass the rule. Kernels called near-identity are usually poor (mean
  <!--n:verdict/moons/near-identity/accuracy-->55.9%<!--/n--> on moons), but some do well (circles:
  <!--n:verdict/circles/near-identity/range-->48.1–80.0%<!--/n-->) [tables/sweep_verdicts.csv].
- Over the sweep the effective rank correlates with accuracy with different signs
  (<!--n:spearman/moons/effective_rank-->-0.77<!--/n--> on moons,
  <!--n:spearman/circles/effective_rank-->+0.22<!--/n--> on circles,
  <!--n:spearman/breast_cancer/effective_rank-->-0.63<!--/n--> on breast_cancer). Kernel-target alignment has the
  same sign everywhere (<!--n:spearman/moons/target_alignment-->+0.83<!--/n-->,
  <!--n:spearman/circles/target_alignment-->+0.93<!--/n-->,
  <!--n:spearman/breast_cancer/target_alignment-->+0.60<!--/n-->), as others found, but it uses labels
  [tables/diagnostic_correlations.csv]. Yet training the bandwidths to maximize it did not
  raise accuracy; see RQ1.

## Claims of the old paper

| Claim | Status | Evidence |
|---|---|---|
| QSVM accuracy is 50.0% ± 0.0% | **Falls** | Artifact of the readout bug; the unchanged v1 code gives 1/16 for every kernel entry [results/v1_original/results.json] |
| The QSVM is unstable and collapses in four of six runs | **Falls** | The two F1 values are those of a constant prediction; the unchanged v1 code gives both on these seeds [results/v1_original/kernel_scores.json]. The tuned ZZ kernel varies less than the VQC on moons (standard deviation <!--n:main/moons/zz-tuned/std-->1.3%<!--/n--> against <!--n:main/moons/vqc/std-->2.7%<!--/n-->, confirmation run <!--n:confirmation/main/moons/zz-tuned/std-->1.2%<!--/n--> against <!--n:confirmation/main/moons/vqc/std-->2.1%<!--/n-->) and circles (<!--n:main/circles/zz-tuned/std-->0.9%<!--/n--> against <!--n:main/circles/vqc/std-->1.5%<!--/n-->, confirmation run <!--n:confirmation/main/circles/zz-tuned/std-->1.0%<!--/n--> against <!--n:confirmation/main/circles/vqc/std-->1.3%<!--/n-->) |
| The fixed ZZFeatureMap fails on this task | **Holds, for another reason** | <!--n:main/moons/zz-fixed/accuracy-->58.5%<!--/n--> on moons; the kernel is close to that of random states, not uniform, and tuning the feature scale removes the failure |
| The VQC is the more reliable model | **Falls as a general claim** | On the unscaled features of the paper the VQC is ahead of the fixed ZZ kernel (<!--n:main/moons/vqc-raw/accuracy-->72.5%<!--/n--> against <!--n:main/moons/zz-fixed/accuracy-->58.5%<!--/n--> on moons), but both are far below their tuned versions. With a tuned scale the ZZ kernel is equivalent to the VQC on moons and circles (confirmation run) and varies less |
| The VQC reaches 81.1% ± 5.8% | **Changes** | With the listed hyperparameters <!--n:replication/paper_protocol/vqc-->69.4% ± 8.8%<!--/n-->, with the unchanged v1 code <!--n:replication/v1_original/vqc-->79.7% ± 8.7%<!--/n-->; tuned and on new seeds <!--n:main/moons/vqc/accuracy-->90.6%<!--/n--> (first study) and <!--n:confirmation/main/moons/vqc/accuracy-->91.7%<!--/n--> (confirmation run) |
| The VQC succeeds because circuit and readout co-adapt | **Partly** | Training the circuit adds <!--n:confirmation/diff/moons/vqc/vqc-frozen-->+1.8 pp<!--/n--> on moons and <!--n:confirmation/diff/circles/vqc/vqc-frozen-->+1.1 pp<!--/n--> on circles in the confirmation run, but a classical layer of the same size does equally well (RQ3) |
| The RBF-SVM beats both quantum models | **Partly** | It has the highest mean of the three on moons and circles in both studies, but in the confirmation run both quantum models are within 2 pp of it there. breast_cancer is undecided |
| The RBF-SVM exceeds 85% on all six seeds | **Falls** | Its lowest value on these seeds is <!--n:replication/paper_protocol/svm/minimum-->80.0%<!--/n--> [results/paper_protocol/per_seed.csv] |
| Fixed feature maps need adaptation or pre-screening | **Partly** | Tuning one scale suffices; training bandwidths adds nothing. Screening detects broken kernels but does not predict accuracy (RQ5) |
| Results are bit-for-bit reproducible on every platform | **Changes** | On one machine <!--n:verify/identical-->1170<!--/n--> of <!--n:verify/runs-->1170<!--/n--> repeated runs were identical, and the replication gives the same accuracies on Linux and macOS (only the adaptive kernel differs from release 2.0.0, because its search was fixed; the old code gives the old values on both). But training amplifies rounding: two equivalent simulations of the VQC disagree in <!--n:implementation/different-->40<!--/n--> of <!--n:implementation/fits-->250<!--/n--> fits, by up to <!--n:implementation/largest-->9.6 pp<!--/n-->, with a mean difference of <!--n:implementation/mean-->+0.02 pp<!--/n--> [results/study/implementation_check.json] |
| Quantum advantage is not automatic | **Consistent** | Nothing here shows an advantage; four simulated qubits cannot decide the question |

## Limitations

- **Scale of the study.** Four simulated qubits, two synthetic datasets with two inputs, one small medical
  dataset, one ansatz and one encoding for the VQC. Nothing here supports or excludes a quantum advantage.
- **breast_cancer.** Its splits share samples. With the corrected test only differences of several points are
  detectable, so most comparisons there are undecided. "Undecided" is not "equal".
- **Preprocessing.** The pipeline of the paper creates much of the scale problem: it expands to degree 3 and
  does not standardize afterwards. Standardizing would not be enough for the ZZ kernel, which reaches
  <!--n:sweep/moons/zz-tuned/1-->63.3%<!--/n--> on moons at scale 1.
- **Equal budgets** means equal numbers of candidates, not equal computing time or search dimensions. The
  intervals do not include the uncertainty of tuning.
- **Edges of the grids.** In the first study <!--n:edge/models-->26<!--/n--> of <!--n:edge/total-->39<!--/n--> tuned models have a value at the edge of its
  grid [tables/tuned_hyperparameters.csv], and some of its significant differences disappeared with wider grids and
  longer training. The wider grids have edges, too: <!--n:confirmation/edge/models-->11<!--/n--> of <!--n:confirmation/edge/total-->18<!--/n--> models of the confirmation run
  [tables/confirmation_tuned_hyperparameters.csv]. The smallest learning rate, 0.01, was selected for
  <!--n:confirmation/edge/learning_rate-->7<!--/n--> of the nine networks, because 0.003 had been left out. The gains at the edges are mostly smaller
  than before, but for the frozen circuit still
  <!--n:confirmation/edge/moons/vqc-frozen-->1.1 pp<!--/n--> on moons and <!--n:confirmation/edge/breast_cancer/vqc-frozen-->1.4 pp<!--/n--> on breast_cancer. The benefit of training the circuit
  could therefore shrink further.
- **Seeds and grids changed together.** The confirmation run cannot fully separate the two reasons why a difference
  changed. The tuning accuracies, which use the same data in both studies, show the effect of grids and training alone.
- **Validation data.** Networks use the validation split for early stopping; SVMs and logistic regression do
  not. This favours the networks slightly.
- **Equivalence.** The margin of 2 pp is a convention set in the protocol. Equivalence tests are not
  corrected for multiplicity.
- **Noise.** Only depolarizing noise. The VQC is not retrained under noise, and C was tuned on exact kernels.
- **Corrected t-test.** Its approximation is usually applied to training sets 5 to 10 times larger than the
  test set (Nadeau & Bengio 2003); here the ratio is 3.5.
- **Diagnostic rule.** Its threshold was set on the tuning seeds of the same datasets, for four qubits.

## Not verified

- Nothing was run on quantum hardware or on a GPU.
- The protocol of the first study was pushed to GitHub together with its results. That it came first follows only
  from the order of the commits ([protocol](../docs/protocol.md#10-changes-after-the-first-version)). The plan of the
  confirmation run was pushed at <!--n:confirmation/plan/pushed-->2026-12-23 13:43:34 UTC<!--/n-->, before its first task finished at <!--n:confirmation/tune/first-->2026-12-23 13:44:47 UTC<!--/n-->.
- The raw outputs behind the tables of the old paper are not in the repository. That its VQC numbers came
  from the repository settings is an inference from the replication.
- Some related work was read only in part or as an abstract; [related_work.md](related_work.md) says which.
