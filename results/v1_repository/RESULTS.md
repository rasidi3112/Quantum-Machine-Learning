# Benchmark results

Seeds: 1001, 1002, 1003, 1004, 1005, 1006. Values are mean ± sample standard deviation on the test set.

| Model | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|
| Hybrid VQC | 76.11% ± 9.05% | 0.750 ± 0.100 | 0.841 ± 0.077 |
| QSVM (angle) | 80.00% ± 6.32% | 0.785 ± 0.076 | 0.883 ± 0.050 |
| QSVM (adaptive ZZ) | 85.56% ± 5.34% | 0.848 ± 0.054 | 0.934 ± 0.027 |
| Classical RBF-SVM | 85.83% ± 4.31% | 0.842 ± 0.051 | 0.941 ± 0.037 |

## Paired comparison with Hybrid VQC

Exact sign-flip permutation test on per-seed accuracy, not corrected for multiple comparisons.

| Model | Mean accuracy difference | p-value |
|---|---|---|
| QSVM (angle) | +3.89 pp | 0.125 |
| QSVM (adaptive ZZ) | +9.44 pp | 0.031 |
| Classical RBF-SVM | +9.72 pp | 0.031 |

## Per-seed results

| Seed | Model | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|---|
| 1001 | Hybrid VQC | 85.00% | 0.847 | 0.911 |
| 1001 | QSVM (angle) | 85.00% | 0.847 | 0.920 |
| 1001 | QSVM (adaptive ZZ) | 90.00% | 0.889 | 0.972 |
| 1001 | Classical RBF-SVM | 93.33% | 0.931 | 0.983 |
| 1002 | Hybrid VQC | 86.67% | 0.857 | 0.902 |
| 1002 | QSVM (angle) | 85.00% | 0.830 | 0.936 |
| 1002 | QSVM (adaptive ZZ) | 93.33% | 0.933 | 0.949 |
| 1002 | Classical RBF-SVM | 88.33% | 0.873 | 0.963 |
| 1003 | Hybrid VQC | 75.00% | 0.746 | 0.902 |
| 1003 | QSVM (angle) | 78.33% | 0.780 | 0.887 |
| 1003 | QSVM (adaptive ZZ) | 81.67% | 0.814 | 0.938 |
| 1003 | Classical RBF-SVM | 83.33% | 0.808 | 0.971 |
| 1004 | Hybrid VQC | 75.00% | 0.746 | 0.788 |
| 1004 | QSVM (angle) | 83.33% | 0.833 | 0.884 |
| 1004 | QSVM (adaptive ZZ) | 86.67% | 0.852 | 0.938 |
| 1004 | Classical RBF-SVM | 85.00% | 0.824 | 0.918 |
| 1005 | Hybrid VQC | 61.67% | 0.582 | 0.724 |
| 1005 | QSVM (angle) | 68.33% | 0.642 | 0.791 |
| 1005 | QSVM (adaptive ZZ) | 81.67% | 0.800 | 0.910 |
| 1005 | Classical RBF-SVM | 83.33% | 0.815 | 0.919 |
| 1006 | Hybrid VQC | 73.33% | 0.724 | 0.816 |
| 1006 | QSVM (angle) | 80.00% | 0.778 | 0.882 |
| 1006 | QSVM (adaptive ZZ) | 80.00% | 0.800 | 0.899 |
| 1006 | Classical RBF-SVM | 81.67% | 0.800 | 0.889 |
