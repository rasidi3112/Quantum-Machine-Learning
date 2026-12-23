# Protocol of the v3 study

This protocol was committed before the tuning and the main runs. The machine-readable design is
[config/study.yaml](../config/study.yaml). [Section 10](#10-changes-after-the-first-version) lists all later
changes and discloses one earlier use of an evaluation seed. [Section 11](#11-confirmation-run) is the plan
of a second run on new seeds.

## 1. Questions

- **RQ1.** Does the ZZFeatureMap fail because of the scale of the features or because of the map?
- **RQ2.** How do VQC, QSVM and classical models compare under the same tuning budget?
- **RQ3.** Does the quantum layer of the VQC contribute, or does its classical readout do the work?
- **RQ4.** How robust are the results to finite shots and gate noise?
- **RQ5.** Can kernel diagnostics separate a constant kernel (the v1 bug), a near-identity kernel and
  a healthy kernel before an SVM is trained?

That the bandwidth of a quantum kernel matters is known ([related work](../paper/related_work.md)).
RQ1 asks how much of *this* published failure it explains.

## 2. What was known before

- Release 2.0.0 reported six seeds (1001–1006) and a bandwidth sweep on their test sets. Those seeds
  are used only to replicate the old paper.
- Short probes on the tuning seeds 9001–9003 set the ranges of the grids in section 4 and the
  threshold in section 7. They showed that the VQC, too, depends strongly on the feature scale, which is
  why every model may tune it.
- One probe of the v2 adaptive kernel used seed 9001 on all rows of breast_cancer, before the rows were
  divided (section 3). It showed feature values up to 2000 and led to a bug fix, not to a tuned value.

## 3. Data

| | moons | circles | breast_cancer |
|---|---|---|---|
| Samples per seed | 300 new samples, noise 0.25 | 300 new samples, noise 0.25, factor 0.5 | 398 fixed rows |
| Train / validation / test | 210 / 30 / 60 | 210 / 30 / 60 | 278 / 40 / 80 |
| Extra test samples | 2000 | 2000 | – |
| Tuning data | seeds 9001–9003 | seeds 9001–9003 | the other 171 rows |

The pipeline is that of the paper: standardization, polynomial expansion of degree 3, PCA to four
features. It is fitted on the training split. An arm can multiply all four features by one factor so
that their training RMS equals the *feature scale* s; "unscaled" means that no factor is applied.

**Separate rows for tuning.** breast_cancer is one fixed sample. Tuning on seeds 9001–9003 with all 569
rows would use rows that later appear in test splits. A stratified subset of 171 rows is therefore
used for tuning only, and the evaluation splits are drawn from the remaining 398.

**Validation split.** Networks use it for early stopping and to choose the checkpoint. SVMs and
logistic regression do not use it, which slightly favours the networks.

## 4. Models and tuning

Every arm has exactly 30 candidates. "C" is {1, 10, 100, 1000, 10000}.

| Arm | Model | Candidates |
|---|---|---|
| `vqc` | Circuit of the paper, readout 4–64–1 | 5 scales × 3 learning rates × 2 patiences |
| `zz-tuned` | SVM on the ZZ fidelity kernel | 6 scales × C |
| `zz-fixed` | Same, features unscaled as in the paper | 30 values of C |
| `zz-adaptive` | Same, one bandwidth per qubit trained by kernel-target alignment | 3 step counts × 2 learning rates × C |
| `angle` | SVM on the RY product kernel | 6 scales × C |
| `rbf` | SVM on the RBF kernel | 6 scales × C |
| `logreg` | Logistic regression | 30 values of C |
| `mlp` | The readout alone, 4–64–1 | as `vqc` |
| `vqc-frozen` | VQC whose circuit keeps its random initial weights | as `vqc` |
| `vqc-classical` | tanh layers with the same 36 parameters instead of the circuit | as `vqc` |
| `vqc-raw` | VQC on unscaled features | 5 learning rates × 2 patiences × 3 dropout rates |
| `vqc-linear`, `vqc-frozen-linear` | VQC and frozen circuit with a linear readout | as `vqc` |

The two scale ranges, 0.02–1 for ZZ and 0.2–10 for the angle and RBF kernels, have the same width. They
are shifted because the pair terms (π − x_i)(π − x_j) make the ZZ kernel about ten times narrower at the
same scale.

A candidate is fitted on five cross-validation folds of each tuning seed, with 70/10/20 proportions as
in the main runs, and scored on the held-out data (moons and circles: 2000 extra samples; breast_cancer:
the fold). The candidate with the highest mean accuracy over the 15 fits is frozen per dataset; ties go
to the first in grid order. Grids are not extended afterwards. Selected values at the edge of a grid are
reported.

Fixed for all networks: Adam, batch size 16, at most 100 epochs, dropout 0.15, gradient norm at most 1,
best validation accuracy as checkpoint, no weight decay.

## 5. Outcome and primary comparisons

The primary outcome is test accuracy: on the 2000 extra samples for moons and circles, on the test split
for breast_cancer. F1, ROC-AUC and the 60-sample test splits are secondary.

Six differences are tested on each of the three datasets:

| Question | Difference |
|---|---|
| RQ1, effect of the scale | `zz-tuned` − `zz-fixed` |
| RQ1, what remains after tuning | `zz-tuned` − `rbf` |
| RQ2 | `vqc` − `rbf` |
| RQ2 | `vqc` − `zz-tuned` |
| RQ3, training the circuit | `vqc` − `vqc-frozen` |
| RQ3, circuit against classical layer | `vqc` − `vqc-classical` |

Everything else is exploratory and labelled as such. The eight exploratory comparisons are listed in the
design file.

## 6. Statistics

- 30 seeds, 2001–2030. All comparisons are paired by seed.
- **moons, circles.** Seeds draw independent data: two-sided paired t-test.
- **breast_cancer.** Splits share rows: corrected resampled t-test of Nadeau and Bengio (2003), with
  variance s²(1/30 + 80/278). It is about three times less sensitive than the uncorrected test, so only
  large differences can be detected there.
- **Multiplicity.** Holm's correction over all 18 primary tests, α = 0.05.
- **Reported.** Mean, standard deviation, 95% confidence interval, mean difference in percentage
  points, Cohen's d of the paired differences, raw and adjusted p-values. Exploratory comparisons have
  unadjusted p-values and support no confirmatory claim.
- **No difference is not equality.** Two models are called equivalent only if two one-sided tests at
  α = 0.05 place the difference within ±2 percentage points.

How the primary results answer the questions, per dataset:

- **RQ1.** The scale is a cause if `zz-tuned` − `zz-fixed` is significantly positive. A deficit of the map
  remains if `zz-tuned` − `rbf` is significantly negative, and none of practical size remains if the two
  are equivalent. Otherwise the second part is undecided.
- **RQ2.** By the sign of significant differences, by equivalence, or undecided.
- **RQ3.** Training the circuit contributes if `vqc` − `vqc-frozen` is significantly positive; it has no
  practical effect if the two are equivalent. The same rule applies to `vqc-classical`.

## 7. Exploratory analyses

- **Scale sweep (RQ1).** Accuracy of `zz-tuned`, `angle`, `rbf` and `vqc` at eleven scales, other
  hyperparameters as tuned. It describes sensitivity and selects nothing.
- **Robustness (RQ4).** Shots {exact, 1024, 128} × depolarizing probability {0, 0.001, 0.003, 0.01, 0.03}
  after every gate on every qubit it touches, with density matrices. Hyperparameters stay as tuned.
  Kernel SVMs are refitted on noisy kernels whose diagonal is set to 1. The VQC is trained without noise
  and only evaluated under it. Kernels and VQC are therefore not ranked against each other; each is
  compared with its own exact result. moons and circles use 500 extra test samples to limit the cost.
  Kernel accuracy at all five values of C is recorded as well, because C was tuned on exact kernels.
- **Diagnostics (RQ5).** The rule in `KernelDiagnostics.verdict` needs only the training kernel. It
  reports *constant* if the off-diagonal standard deviation is below 10⁻⁶, *near-identity* if the
  effective rank exceeds half of that of as many Haar-random states, and *healthy* otherwise. The factor
  one half was set on the tuning seeds. The rule is applied to kernels of known kind, exact and with 1024
  and 128 shots: the v1 kernel (constant), `zz-fixed` (near-identity), and the three tuned kernels
  (healthy). Rank correlations between the diagnostics and accuracy over the scale sweep are reported.
- **Bayes accuracy** of moons and circles, as a ceiling.

## 8. Execution

Stages run in this order: `tune`, `main`, `robustness`, `kernels`, `verify`. Each finished task is
appended to a file in `results/study/raw/`, so interrupted stages resume. Versions and durations are in
`results/study/environment.json`. `verify` repeats seeds 2001, 2011 and 2021 for all arms. All tables and
figures are built from the raw files by one command.

If the pilot predicts more than 12 hours, exploratory parts are reduced first, in this order: the VQC in
the scale sweep, the linear-readout arms, the noise levels. The 30 seeds of the primary comparisons are
kept.

**Pilot.** One task per arm and stage on seed 9001 predicted 3.4 hours with six processes
([pilot.json](../results/study/pilot.json)), so nothing was reduced.

## 9. Limits known in advance

- Four qubits, exact or density-matrix simulation, no hardware. Nothing here can show or exclude a
  quantum advantage.
- Two synthetic datasets with two input features and one small medical dataset.
- The degree-3 expansion before the PCA comes from the paper. It produces heavy-tailed features and is
  probably not the best preprocessing for breast_cancer.
- Hyperparameters are frozen per dataset, so the intervals do not include the uncertainty of tuning.

## 10. Changes after the first version

*Disclosure.* Before the first version was committed, an early form of the unit tests fitted a few untuned
models on seed 2001. Only pass or fail was shown. The tests now use other seeds.

1. *While tuning was running, before any main run:* the eight exploratory comparisons were listed in the
   design file, so that they cannot be picked by their results.
2. *Before any main run:* the VQC was simulated gate by gate for every batch, which would have made tuning take
   about three hours. The trained layers are now applied as one matrix to encoded states that are computed once
   per fit. Outputs and gradients agree with PennyLane to 10⁻⁵ (tested), and the twelve VQC runs of the
   replication gave the same accuracies and epochs as before. Tuning was restarted from the beginning
   after 50 of 3510 tasks. The design did not change. Individual fits can still differ, because training
   amplifies rounding: see [implementation_check.json](../results/study/implementation_check.json).
3. *After the main and kernel stages (post hoc):* the scale sweep showed kernels that perform at chance
   although the RQ5 rule calls them healthy. A table that applies the rule to all sweep kernels was added to
   measure this. The rule itself was not changed.
4. *After all stages:* `verify` now repeats all 1170 main runs instead of 117, which the faster simulation
   allows. Every raw line now also contains the hyperparameters of its task.
5. *After all stages:* the first 33 commits were initially pushed to the branch `research/v3` with a wrong date,
   18 December 2026. The branch `research/v3-real-dates` has the same commits with their real times on
   23 December 2026. Only dates and hashes changed, and the code revisions in
   [environment.json](../results/study/environment.json) were updated to the new hashes. The protocol was
   pushed together with the results. The order of the commits shows that it came first, but the push time
   on GitHub does not prove it.
6. *After the first study (post hoc):* the table of tuned values shows how much tuning accuracy is lost
   without a value at the edge of its grid. The Bayes accuracy is integrated instead of estimated from
   samples, which changes it on circles from 83.7% to <!--n:bayes/circles-->83.4%<!--/n-->. No test depends on either.

## 11. Confirmation run

*Written after the first study and before any confirmation run.* The design is
[config/confirmation.yaml](../config/confirmation.yaml).

### Why

Three weaknesses of the first study cannot be repaired with its own data:

1. Its protocol reached GitHub together with the results (section 10).
2. Many selected hyperparameters lie at the edge of their grid
   ([findings](../paper/findings.md#limitations)).
3. Probes on tuning seeds after the study showed that the frozen circuit keeps improving on moons when it
   may train for more than 100 epochs, while the VQC does not. The benefit of training the circuit (RQ3) may
   therefore come from the limit on training.

### What changes

| | First study | Confirmation run |
|---|---|---|
| Evaluation seeds | 2001–2030 | 3001–3030, never used before |
| Arms | 13 | the six of the primary comparisons |
| Candidates per arm | 30 | 54 |
| Epochs of the networks | at most 100 | at most 1000 |
| Patience | 10, 30 | 30, 100, 300 |
| Learning rates | 0.003, 0.01, 0.03 | 0.01, 0.03, 0.1 |
| Scales of `vqc` and `vqc-frozen` | 0.1–2 | 0.05–2 |
| Scales of `vqc-classical` | 0.1–2 | 0.2–10 |
| Scales of `zz-tuned` | 0.02–1 | 0.01–0.5 |
| Scales of `rbf` | 0.2–10 | 0.1–5 |
| C | 1–10⁴ | 10⁻²–10⁶ |
| C of `zz-fixed` | 10⁻³–10⁴ | 10⁻³–10⁶ |

Everything else is as in sections 3 to 6: data, tuning seeds 9001–9003, selection, outcome, the 18 tests with
Holm's correction and the margin of ±2 percentage points. No other comparison is tested. The exploratory
stages are not repeated, so the answers to RQ4 and RQ5 stay tied to the hyperparameters of the first study.

The ranges were set with probes on the tuning seeds 9001 and 9002 only. There, a learning rate of 0.3 was never
the best value, more than 1000 epochs hardly improved the frozen circuit, and C = 10⁷ was no better than 10⁶.

### Rules

- A significant difference of the first study is *confirmed* if it is significant again with the same sign
  after Holm's correction. An equivalence is confirmed if the two one-sided tests support it again. The
  function `confirmation_table` in `qml_app/report.py` applies these rules and is part of this plan.
- Where the studies disagree, the confirmation run decides, because its grids are wider, its networks train
  longer and its plan was public first. Both results are reported.
- The seeds of moons and circles give new data. breast_cancer gives new splits of the same 398 rows, which
  tests the dependence on grids and splits but is not independent evidence.
- Everything is reported, also if it contradicts the first study.

### Order of events

This plan and the analysis code are pushed before tuning starts. The push time is in GitHub's
[activity log](https://github.com/rasidi3112/Quantum-Machine-Learning/activity?ref=research/v3-real-dates), and
every raw line of the run records when its task finished. This shows that the plan was public before the
results. It cannot show that nobody tried these seeds in private before.

### Outcome

*Added after the run.* The plan reached GitHub as commit `<!--n:confirmation/plan/commit-->01d21c1<!--/n-->` at <!--n:confirmation/plan/pushed-->2026-12-23 13:43:34 UTC<!--/n-->. The first tuning task finished at
<!--n:confirmation/tune/first-->2026-12-23 13:44:47 UTC<!--/n-->, and the main runs finished between <!--n:confirmation/main/first-->2026-12-23 14:52:28 UTC<!--/n--> and
<!--n:confirmation/main/last-->2026-12-23 14:56:50 UTC<!--/n-->. All stages ran from a fresh clone of that commit. There was no deviation from this plan. Results
are in [paper/findings.md](../paper/findings.md#confirmation-run).

One weakness of the plan showed afterwards. The smallest learning rate of the first study, 0.003, had been left
out, and the new smallest value, 0.01, was then selected for most networks.

## 12. Analyses outside the protocol

*Added with version 3.1.0, after both studies.* Sections 1 to 11 are unchanged. The analyses in
[supplement/](../supplement/README.md) were made while version 4 of the paper was written. They are exploratory, repeat
no tuning and change no decision rule. Two of them change how results of the studies are read:

- **Diagonal of noisy kernels.** Section 7 sets the diagonal of noisy training kernels to 1. The losses of the tuned
  ZZ kernel under gate noise come mostly from this rule and not from the noise
  ([findings](../paper/findings.md#gate-noise-and-the-diagonal-of-the-kernel)).
- **Second platform.** All main runs were repeated on Linux x86-64. The benefit of training the circuit on circles
  (RQ3) is not significant there ([findings](../paper/findings.md#second-platform)). By the rules of section 11 the
  confirmation run decides, and its result stands as reported. We no longer regard this benefit as established.
