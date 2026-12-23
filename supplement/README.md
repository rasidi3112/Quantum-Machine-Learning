# Supplement to version 4 of the paper

*Reproducible Benchmarks Reveal Feature-Scale Sensitivity of Quantum Kernel Methods and Hybrid
Variational Classifiers on NISQ Simulators*, Ahmad Rasidi, version 4, December 2026.

The main code and all raw results of the two studies are in the repository
<https://github.com/rasidi3112/Quantum-Machine-Learning> (version 3.0.0, commit `bef569c`). This archive
contains the analyses that were added while the paper was written. None of them was part of the protocol.

| Section of the paper | Script | Result files |
|---|---|---|
| 4.2, F1-scores of the constant kernel | `constant_kernel.py`, `old_kernel.py` | `results/constant_kernel.csv`, `results/old_kernel_linux.csv` |
| 4.3 and 4.7, alternative tests and variances | `extra_checks.py` | `results/extra_checks_*.csv` |
| 4.4, similarity within and between classes | `class_similarity.py` | `results/class_similarity.csv` |
| 4.5, neighboring samples under the unscaled kernel | `neighbours.py` | `results/neighbours.csv` |
| 4.5, width of the ZZ kernel and Gaussian limit | `kernel_width.py`, `gaussian_limit.py` | `results/gaussian_limit.csv` |
| 4.8, gate noise and the diagonal of the kernel | `noisy_diagonal.py`, `noisy_states.c` | `results/noisy_diagonal.csv` |
| 4.10, second platform | `second_platform.py` | `second_platform_runs/`, `results/platforms_*` |
| Figures 1 to 7 | `figures.py` | `figures/` |

## How to run

The scripts need the Python environment of the repository (`requirements.txt`). `noisy_diagonal.py` also needs a
C compiler. Every script takes the path of the repository, for example:

    git clone https://github.com/rasidi3112/Quantum-Machine-Learning
    git -C Quantum-Machine-Learning checkout bef569c
    python extra_checks.py Quantum-Machine-Learning
    python noisy_diagonal.py Quantum-Machine-Learning --check   # compares the C code with PennyLane
    python noisy_diagonal.py Quantum-Machine-Learning           # about one minute

`kernel_width.py` needs no argument. `old_kernel.py` runs the old code and takes a checkout of its last commit:

    git clone https://github.com/rasidi3112/Quantum-Machine-Learning old
    git -C old checkout 56728a6
    python old_kernel.py old                                    # about 20 minutes

## Notes on the data

- `results/constant_kernel.csv` counts in how many of 200 repeats the SVM of the old code assigns class 1 to everything,
  with other random folds of its probability calibration and with rounding errors in the kernel.
- `results/old_kernel_linux.csv` holds the runs of the old kernel code on the Linux computer (PennyLane 0.45.1). The runs
  on the Apple computer (PennyLane 0.43.0) are in `results/v1_original/kernel_scores.json` in the repository.
- `second_platform_runs/*_main.jsonl` are the 1,170 and 540 evaluation runs, repeated on Linux x86-64 (Intel Xeon,
  Python 3.13.18) with the code of commit `bef569c`. They have the format of `results/*/raw/main.jsonl` in the
  repository. The files `*_environment.json` list the library versions.
- In `results/noisy_diagonal.csv`, the rows with the diagonal "set to 1" repeat the robustness stage of the first
  study with the same random numbers. On Linux, 2,649 of these 2,700 runs give the same accuracy as on the first
  platform, and no mean differs by more than 0.2 percentage points. The rows with the diagonal "measured" differ
  from them only in the diagonal.
- `figure_data/` contains unrounded statistics written by the report command of the repository.
- Accuracies are fractions, not percentages.
