"""Interval estimates and paired tests over repeated seeds.

Seeds of the synthetic datasets draw new data, so their results are independent and the usual
t statistics apply. Splits of breast_cancer share rows. ``overlap``, the ratio of test to
training samples, adds the variance term of Nadeau and Bengio (2003) for such splits:
the variance of the mean is s^2 (1/n + overlap) instead of s^2 / n.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Interval:
    n: int
    mean: float
    std: float
    low: float
    high: float


@dataclass(frozen=True)
class PairedComparison:
    """Mean of a - b with its 95% interval, test and standardized size."""

    difference: Interval
    p_value: float
    effect_size: float  # Cohen's d of the paired differences
    p_equivalence: float  # two one-sided tests against the margin


def mean_interval(values: Sequence[float], overlap: float = 0.0) -> Interval:
    """Mean, sample standard deviation and 95% t interval."""
    x = np.asarray(values, dtype=float)
    n, mean, std = len(x), float(x.mean()), float(x.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, n - 1)) * std * np.sqrt(1 / n + overlap)
    return Interval(n, mean, std, mean - half_width, mean + half_width)


def paired_comparison(
    a: Sequence[float], b: Sequence[float], overlap: float = 0.0, margin: float = 0.02
) -> PairedComparison:
    """Two-sided paired t-test and equivalence test within +/- ``margin``."""
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    interval = mean_interval(differences, overlap)
    n, mean, std = interval.n, interval.mean, interval.std
    if std == 0:
        p_value = 1.0 if mean == 0 else 0.0
        return PairedComparison(
            interval, p_value, 0.0 if mean == 0 else np.inf * np.sign(mean), 0.0
        )
    error = std * np.sqrt(1 / n + overlap)
    p_value = 2 * stats.t.sf(abs(mean) / error, n - 1)
    p_equivalence = stats.t.sf((margin - abs(mean)) / error, n - 1)
    return PairedComparison(interval, float(p_value), mean / std, float(p_equivalence))


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm's step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def paired_permutation_pvalue(a: np.ndarray, b: np.ndarray, resamples: int = 100_000) -> float:
    """Two-sided sign-flip test for paired samples.

    Up to 16 pairs all sign patterns are enumerated, so six seeds cannot give less than
    2 / 2**6 = 0.031. The number of patterns doubles with every pair, so larger samples
    use ``resamples`` random patterns.
    """
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(differences)

    def at_least_as_extreme(signs: np.ndarray) -> np.ndarray:
        return np.abs(signs @ differences) >= abs(differences.sum()) - 1e-12 * n

    if n <= 16:
        return float(at_least_as_extreme(np.array(list(product((-1, 1), repeat=n)))).mean())
    signs = np.random.default_rng(0).choice((-1, 1), size=(resamples, n))
    return float((at_least_as_extreme(signs).sum() + 1) / (resamples + 1))
