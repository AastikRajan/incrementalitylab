import numpy as np
from src.metrics import bootstrap_metrics, paired_diff_ci


def test_paired_diff_ci_worked_example():
    # differences 0, 1, ..., 100: mean 50, 2.5th percentile 2.5, 97.5th percentile 97.5
    mean, lo, hi = paired_diff_ci(np.arange(101) + 5.0, np.full(101, 5.0))
    assert (mean, lo, hi) == (50.0, 2.5, 97.5)


def test_pairing_removes_shared_noise():
    # b spreads from 0 to 100, a is always b + 1: each one's own interval is wide and they overlap,
    # but the paired difference is exactly 1
    b = np.arange(101.0)
    mean, lo, hi = paired_diff_ci(b + 1.0, b)
    assert (mean, lo, hi) == (1.0, 1.0, 1.0)


def test_pairing_is_resample_by_resample():
    # a = 100 - b: a and b have the same spread (percentiles 2.5 and 97.5 each), so differencing their
    # intervals would give [0, 0]; resample by resample the differences run -100, -98, ..., 100,
    # whose 2.5th and 97.5th percentiles are -95 and 95
    b = np.arange(101.0)
    mean, lo, hi = paired_diff_ci(100.0 - b, b)
    assert (mean, lo, hi) == (0.0, -95.0, 95.0)


def test_policies_share_resamples():
    # Two calls with the same seed must draw the same resamples whatever the predictions,
    # so per-resample arrays of two policies can be differenced
    rng = np.random.default_rng(1)
    n = 2000
    y = rng.binomial(1, 0.05, n)
    w = rng.binomial(1, 0.85, n)
    p_a = rng.uniform(size=n)
    p_b = p_a.copy()
    a = bootstrap_metrics(y, w, p_a, n_bootstraps=20, random_state=42)['samples']['lift_20']
    b = bootstrap_metrics(y, w, p_b, n_bootstraps=20, random_state=42)['samples']['lift_20']
    assert len(a) == 20
    assert paired_diff_ci(a, b) == (0.0, 0.0, 0.0)
    # a different seed draws different resamples
    c = bootstrap_metrics(y, w, p_a, n_bootstraps=20, random_state=7)['samples']['lift_20']
    assert not np.array_equal(a, c)
