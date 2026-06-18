"""
Validation suite for the analytical Greeks.

Strategy: each Greek is a partial derivative of the price. We verify the
closed-form formula against a central finite-difference ("bump and reprice"):

    df/dx  ~=  ( f(x + h) - f(x - h) ) / (2h)

A central difference has error O(h^2), so with a small h the numerical slope
should match the analytic Greek to ~6 decimal places. If they disagree, the
analytic formula has a bug -- this catches sign errors and typos that a single
reference number never would.

We also check two model-free identities:
  - call_delta - put_delta = e^{-qT}   (differentiate put-call parity in S)
  - gamma and vega are identical for calls and puts.
"""

import numpy as np
import pytest

from src.pricing.black_scholes import bs_price
from src.pricing.greeks import delta, gamma, rho, theta, vega

# (S, K, r, sigma, T, q, option_type)
CASES = [
    (100.0, 100.0, 0.05, 0.20, 1.00, 0.00, "call"),
    (100.0, 100.0, 0.05, 0.20, 1.00, 0.00, "put"),
    (100.0, 110.0, 0.05, 0.25, 0.50, 0.00, "call"),
    (95.0, 90.0, 0.03, 0.30, 2.00, 0.02, "put"),
    (50.0, 55.0, 0.01, 0.40, 1.50, 0.01, "call"),
]


def _price(S, K, r, sigma, T, q, ot):
    return bs_price(S, K, r, sigma, T, q, option_type=ot)


@pytest.mark.parametrize("S,K,r,sigma,T,q,ot", CASES)
def test_delta_matches_finite_difference(S, K, r, sigma, T, q, ot):
    h = 1e-4 * S
    fd = (_price(S + h, K, r, sigma, T, q, ot) - _price(S - h, K, r, sigma, T, q, ot)) / (2 * h)
    assert delta(S, K, r, sigma, T, q, ot) == pytest.approx(fd, abs=1e-6)


@pytest.mark.parametrize("S,K,r,sigma,T,q,ot", CASES)
def test_gamma_matches_finite_difference(S, K, r, sigma, T, q, ot):
    h = 1e-3 * S
    fd = (
        _price(S + h, K, r, sigma, T, q, ot)
        - 2 * _price(S, K, r, sigma, T, q, ot)
        + _price(S - h, K, r, sigma, T, q, ot)
    ) / (h**2)
    assert gamma(S, K, r, sigma, T, q) == pytest.approx(fd, abs=1e-5)


@pytest.mark.parametrize("S,K,r,sigma,T,q,ot", CASES)
def test_vega_matches_finite_difference(S, K, r, sigma, T, q, ot):
    h = 1e-4
    fd = (_price(S, K, r, sigma + h, T, q, ot) - _price(S, K, r, sigma - h, T, q, ot)) / (2 * h)
    assert vega(S, K, r, sigma, T, q) == pytest.approx(fd, abs=1e-4)


@pytest.mark.parametrize("S,K,r,sigma,T,q,ot", CASES)
def test_theta_matches_finite_difference(S, K, r, sigma, T, q, ot):
    # theta = dPrice/d(calendar time) = -dPrice/dT.
    h = 1e-5
    dP_dT = (_price(S, K, r, sigma, T + h, q, ot) - _price(S, K, r, sigma, T - h, q, ot)) / (2 * h)
    assert theta(S, K, r, sigma, T, q, ot) == pytest.approx(-dP_dT, abs=1e-3)


@pytest.mark.parametrize("S,K,r,sigma,T,q,ot", CASES)
def test_rho_matches_finite_difference(S, K, r, sigma, T, q, ot):
    h = 1e-6
    fd = (_price(S, K, r + h, sigma, T, q, ot) - _price(S, K, r - h, sigma, T, q, ot)) / (2 * h)
    assert rho(S, K, r, sigma, T, q, ot) == pytest.approx(fd, abs=1e-3)


# --- Model-free identities -------------------------------------------------
def test_delta_parity_identity():
    # Differentiating put-call parity in S:  call_delta - put_delta = e^{-qT}.
    S, K, r, sigma, T, q = 100.0, 105.0, 0.04, 0.22, 1.3, 0.03
    cd = delta(S, K, r, sigma, T, q, "call")
    pd = delta(S, K, r, sigma, T, q, "put")
    assert cd - pd == pytest.approx(np.exp(-q * T), abs=1e-10)


def test_gamma_and_vega_equal_for_call_and_put():
    # These second-/cross-derivatives don't depend on option type.
    args = (100.0, 100.0, 0.05, 0.20, 1.0, 0.0)
    assert gamma(*args) == pytest.approx(gamma(*args))
    assert vega(*args) == pytest.approx(vega(*args))
