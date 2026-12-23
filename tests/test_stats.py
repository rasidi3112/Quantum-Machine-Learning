from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from qml_app.stats import holm, mean_interval, paired_comparison, paired_permutation_pvalue

RNG = np.random.default_rng(0)
A = RNG.normal(0.85, 0.03, 30)
B = A - 0.01 + RNG.normal(0, 0.02, 30)


def test_independent_seeds_give_the_ordinary_paired_t_test():
    result = paired_comparison(A, B)
    reference = stats.ttest_rel(A, B)
    assert result.p_value == pytest.approx(reference.pvalue)
    interval = reference.confidence_interval()
    assert (result.difference.low, result.difference.high) == pytest.approx(interval)
    assert result.effect_size == pytest.approx((A - B).mean() / (A - B).std(ddof=1))


def test_overlap_adds_the_nadeau_bengio_variance_term():
    d = A - B
    t = d.mean() / np.sqrt((1 / 30 + 80 / 278) * d.var(ddof=1))
    assert paired_comparison(A, B, overlap=80 / 278).p_value == pytest.approx(
        2 * stats.t.sf(abs(t), 29)
    )
    widths = [i.high - i.low for i in (mean_interval(A), mean_interval(A, overlap=80 / 278))]
    assert widths[1] / widths[0] == pytest.approx(np.sqrt(1 + 30 * 80 / 278))


def test_equivalence_test_against_two_one_sided_t_tests():
    d = A - B
    one_sided = [
        stats.ttest_1samp(d, -0.02, alternative="greater").pvalue,
        stats.ttest_1samp(d, 0.02, alternative="less").pvalue,
    ]
    assert paired_comparison(A, B, margin=0.02).p_equivalence == pytest.approx(max(one_sided))


def test_identical_results_are_equal_and_equivalent():
    result = paired_comparison(A, A)
    assert (result.p_value, result.effect_size, result.p_equivalence) == (1.0, 0.0, 0.0)


def test_holm_on_known_values():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm([0.9, 0.8]), [1.0, 1.0])


def test_permutation_test_bounds():
    a = np.arange(6.0)
    assert paired_permutation_pvalue(a + 1, a) == pytest.approx(2 / 64)
    assert paired_permutation_pvalue(a, a) == 1.0


def test_permutation_test_handles_thirty_seeds():
    noise = RNG.normal(0, 0.05, 30)
    assert paired_permutation_pvalue(noise + 0.1, np.zeros(30)) < 0.001
    centred = noise - noise.mean() + 0.005
    t_test = stats.ttest_1samp(centred, 0).pvalue
    assert paired_permutation_pvalue(centred, np.zeros(30)) == pytest.approx(t_test, abs=0.02)
