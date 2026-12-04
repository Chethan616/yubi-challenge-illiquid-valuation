"""Coverage guarantees of the calibration layer, checked on adversarial and exchangeable data."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ivp.model.conformal import MondrianACI, SortedWindow, aci_bound, conformal_quantile

GAMMA = 0.01


def _run_aci(scores_fn, T, level=0.9, gamma=GAMMA, seed=0):
    aci = MondrianACI(np.array([level]), n_categories=1, gamma=gamma, window=200, min_scores=10)
    rng = np.random.default_rng(seed)
    misses = 0
    for t in range(T):
        q_raw, _ = aci.multipliers(0)
        s = scores_fn(t, q_raw[0], rng)
        misses += aci.update(0, s, q_raw)[0]
    return misses / T


ADVERSARIES = {
    # always lands just outside the current threshold whenever it can
    "just_outside": lambda t, q, rng: (q + 1e-6) if np.isfinite(q) else 1e9,
    # alternates between inside and outside
    "alternating": lambda t, q, rng: (q + 1.0) if (t % 2 and np.isfinite(q)) else 0.0,
    # abrupt 10x scale shift half way (regime change)
    "regime_shift": lambda t, q, rng: abs(rng.standard_normal()) * (10.0 if t > 2500 else 1.0),
    # heavy tails (Cauchy)
    "cauchy": lambda t, q, rng: abs(rng.standard_cauchy()),
    # slowly trending scale
    "drift": lambda t, q, rng: abs(rng.standard_normal()) * (1 + t / 500),
}


@pytest.mark.parametrize("name", sorted(ADVERSARIES))
@pytest.mark.parametrize("level", [0.8, 0.9, 0.95])
def test_aci_long_run_miscoverage_bound_holds_for_any_sequence(name, level):
    """Gibbs & Candes (2021), Prop. 4.1: |miss_rate - alpha| <= (max(a1, 1-a1) + gamma) / (gamma T)."""
    T = 5000
    miss = _run_aci(ADVERSARIES[name], T, level)
    alpha = 1 - level
    assert abs(miss - alpha) <= aci_bound(alpha, GAMMA, T) + 1e-12


def test_split_conformal_finite_sample_validity():
    """For exchangeable scores, P(score_{n+1} <= q) is in [1-alpha, 1-alpha + 1/(n+1)]."""
    rng = np.random.default_rng(42)
    n, alpha, trials = 99, 0.1, 4000
    hits = 0
    for _ in range(trials):
        s = rng.exponential(size=n + 1)
        q = conformal_quantile(s[:n], np.array([alpha]))[0]
        hits += s[n] <= q
    cov = hits / trials
    se = np.sqrt(0.9 * 0.1 / trials)
    assert 1 - alpha - 3 * se <= cov <= 1 - alpha + 1 / (n + 1) + 3 * se


def test_conformal_quantile_edge_cases():
    s = np.array([0.1, 0.2, 0.3])
    assert np.isinf(conformal_quantile(s, np.array([0.05]))[0])  # rank exceeds n -> unbounded
    assert conformal_quantile(s, np.array([1.0]))[0] == 0.0
    assert np.isinf(conformal_quantile(np.array([]), np.array([0.1]))[0])


def test_nested_intervals_are_monotone_in_level():
    levels = np.array([0.5, 0.8, 0.9, 0.95, 0.99])
    aci = MondrianACI(levels, 1, gamma=0.2, window=50, min_scores=5)
    rng = np.random.default_rng(3)
    for _ in range(400):  # aggressive gamma makes raw thresholds cross; nesting must fix it
        raw, nested = aci.multipliers(0)
        assert np.all(nested[1:] >= nested[:-1])  # inf-safe (np.diff gives inf-inf=nan)
        assert np.all(nested >= np.maximum(raw, 0) - 1e-15)
        aci.update(0, abs(rng.standard_cauchy()), raw)


def test_mondrian_categories_are_independent():
    aci = MondrianACI(np.array([0.9]), 2, gamma=0.05, window=100, min_scores=5)
    for _ in range(200):
        raw, _ = aci.multipliers(0)
        aci.update(0, 1e9, raw)  # category 0 misses constantly
    assert aci.alpha_t[1, 0] == pytest.approx(0.1)  # category 1 untouched


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(min_value=0, max_value=1e6, allow_nan=False), min_size=1, max_size=300),
       st.integers(min_value=1, max_value=50))
def test_sorted_window_matches_naive(xs, maxlen):
    w = SortedWindow(maxlen)
    for x in xs:
        w.append(x)
    assert w.sorted == sorted(xs[-maxlen:])
