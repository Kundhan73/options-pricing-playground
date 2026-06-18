"""
Validation suite for the Monte Carlo pricer.

The central claim: Monte Carlo agrees with the (already-verified) Black-Scholes
baseline. Concretely --
  1. The BS price lands inside the MC confidence interval (both call and put).
  2. The standard error shrinks like 1/sqrt(n) as paths increase.
  3. Antithetic variates tighten the interval for the same number of draws.

We fix the RNG seed so these tests are deterministic.
"""

import numpy as np
import pytest

from src.pricing.black_scholes import bs_call_price, bs_put_price
from src.pricing.monte_carlo import mc_price

CONTRACTS = [
    (100.0, 100.0, 0.05, 0.20, 1.00, 0.00),
    (100.0, 110.0, 0.05, 0.20, 1.00, 0.00),
    (50.0, 55.0, 0.03, 0.25, 2.00, 0.02),
]


@pytest.mark.parametrize("S,K,r,sigma,T,q", CONTRACTS)
def test_mc_call_ci_contains_bs(S, K, r, sigma, T, q):
    bs = bs_call_price(S, K, r, sigma, T, q)
    mc = mc_price(S, K, r, sigma, T, q, "call", n_sims=200_000, seed=7)
    assert mc.ci_low <= bs <= mc.ci_high


@pytest.mark.parametrize("S,K,r,sigma,T,q", CONTRACTS)
def test_mc_put_ci_contains_bs(S, K, r, sigma, T, q):
    bs = bs_put_price(S, K, r, sigma, T, q)
    mc = mc_price(S, K, r, sigma, T, q, "put", n_sims=200_000, seed=7)
    assert mc.ci_low <= bs <= mc.ci_high


def test_standard_error_shrinks_like_sqrt_n():
    # 4x the paths should roughly halve the standard error.
    small = mc_price(100, 100, 0.05, 0.20, 1.0, n_sims=50_000, seed=1)
    large = mc_price(100, 100, 0.05, 0.20, 1.0, n_sims=200_000, seed=1)
    ratio = small.std_error / large.std_error
    assert ratio == pytest.approx(2.0, rel=0.15)


def test_antithetic_reduces_standard_error():
    plain = mc_price(100, 100, 0.05, 0.20, 1.0, n_sims=100_000, seed=3, antithetic=False)
    anti = mc_price(100, 100, 0.05, 0.20, 1.0, n_sims=100_000, seed=3, antithetic=True)
    assert anti.std_error < plain.std_error


def test_mc_invalid_option_type_raises():
    with pytest.raises(ValueError):
        mc_price(100, 100, 0.05, 0.20, 1.0, option_type="straddle")
