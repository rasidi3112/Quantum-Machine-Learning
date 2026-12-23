# Benchmark results

Seeds: 1001, 1002, 1003, 1004, 1005, 1006. Values are mean ± sample standard deviation on the test set.

| Model | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|
| Hybrid VQC | 69.44% ± 8.80% | 0.680 ± 0.093 | 0.732 ± 0.120 |
| QSVM (ZZFeatureMap) | 51.94% ± 6.95% | 0.502 ± 0.049 | 0.557 ± 0.062 |
| QSVM (angle) | 79.17% ± 7.28% | 0.775 ± 0.084 | 0.887 ± 0.051 |
| QSVM (adaptive ZZ) | 84.44% ± 5.02% | 0.839 ± 0.049 | 0.936 ± 0.023 |
| Classical RBF-SVM | 85.56% ± 4.04% | 0.842 ± 0.041 | 0.943 ± 0.038 |

## Paired comparison with Hybrid VQC

Exact sign-flip permutation test on per-seed accuracy, not corrected for multiple comparisons.

| Model | Mean accuracy difference | p-value |
|---|---|---|
| QSVM (ZZFeatureMap) | -17.50 pp | 0.031 |
| QSVM (angle) | +9.72 pp | 0.031 |
| QSVM (adaptive ZZ) | +15.00 pp | 0.031 |
| Classical RBF-SVM | +16.11 pp | 0.031 |

## Per-seed results

| Seed | Model | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|---|
| 1001 | Hybrid VQC | 78.33% | 0.772 | 0.800 |
| 1001 | QSVM (ZZFeatureMap) | 58.33% | 0.490 | 0.621 |
| 1001 | QSVM (angle) | 86.67% | 0.862 | 0.936 |
| 1001 | QSVM (adaptive ZZ) | 88.33% | 0.868 | 0.970 |
| 1001 | Classical RBF-SVM | 91.67% | 0.909 | 0.984 |
| 1002 | Hybrid VQC | 81.67% | 0.807 | 0.898 |
| 1002 | QSVM (ZZFeatureMap) | 60.00% | 0.571 | 0.609 |
| 1002 | QSVM (angle) | 86.67% | 0.846 | 0.940 |
| 1002 | QSVM (adaptive ZZ) | 91.67% | 0.915 | 0.944 |
| 1002 | Classical RBF-SVM | 88.33% | 0.873 | 0.969 |
| 1003 | Hybrid VQC | 63.33% | 0.607 | 0.637 |
| 1003 | QSVM (ZZFeatureMap) | 46.67% | 0.484 | 0.562 |
| 1003 | QSVM (angle) | 73.33% | 0.714 | 0.888 |
| 1003 | QSVM (adaptive ZZ) | 83.33% | 0.828 | 0.944 |
| 1003 | Classical RBF-SVM | 85.00% | 0.830 | 0.972 |
| 1004 | Hybrid VQC | 70.00% | 0.690 | 0.812 |
| 1004 | QSVM (ZZFeatureMap) | 41.67% | 0.426 | 0.454 |
| 1004 | QSVM (angle) | 80.00% | 0.806 | 0.869 |
| 1004 | QSVM (adaptive ZZ) | 85.00% | 0.842 | 0.933 |
| 1004 | Classical RBF-SVM | 85.00% | 0.824 | 0.923 |
| 1005 | Hybrid VQC | 61.67% | 0.582 | 0.613 |
| 1005 | QSVM (ZZFeatureMap) | 51.67% | 0.508 | 0.519 |
| 1005 | QSVM (angle) | 68.33% | 0.642 | 0.801 |
| 1005 | QSVM (adaptive ZZ) | 78.33% | 0.780 | 0.924 |
| 1005 | Classical RBF-SVM | 83.33% | 0.815 | 0.921 |
| 1006 | Hybrid VQC | 61.67% | 0.623 | 0.633 |
| 1006 | QSVM (ZZFeatureMap) | 53.33% | 0.533 | 0.577 |
| 1006 | QSVM (angle) | 80.00% | 0.778 | 0.887 |
| 1006 | QSVM (adaptive ZZ) | 80.00% | 0.800 | 0.900 |
| 1006 | Classical RBF-SVM | 80.00% | 0.800 | 0.888 |
