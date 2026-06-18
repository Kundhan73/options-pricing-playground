"""
Validation suite for the Black-Scholes pricer.

These tests are organised by *what kind of truth* they check, strongest first:

  1. Put-call parity      -- model-free; must hold for ANY arbitrage-free prices.
  2. No-arbitrage bounds  -- the price must live inside its allowed corridor.
  3. Reference values     -- exact match against known textbook numbers.
  4. Limiting behaviour   -- T->0, sigma->0, deep ITM/OTM, monotonicity.
  5. Vectorisation        -- the formula broadcasts over array inputs.
"""

import numpy as np
import pytest

from src.pricing.black_scholes import bs_call_price, bs_put_price, bs_price

# A spread of contracts to test across, not just one lucky set of inputs.
# (S, K, r, sigma, T, q)
CONTRACTS = [
    (100.0, 100.0, 0.05, 0.20, 1.00, 0.00),   # the canonical at-the-money case
    (100.0, 110.0, 0.05, 0.20, 1.00, 0.00),   # out-of-the-money call
    (100.0, 90.0, 0.05, 0.20, 1.00, 0.00),    # in-the-money call
    (100.0, 100.0, 0.01, 0.40, 0.50, 0.00),   # high vol, short dated
    (50.0, 55.0, 0.03, 0.25, 2.00, 0.02),     # with a dividend yield
    (100.0, 100.0, 0.00, 0.20, 1.00, 0.00),   # zero rate
]


# ---------------------------------------------------------------------------
# 1. Put-call parity:  C - P = S*e^{-qT} - K*e^{-rT}   (model-free)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("S,K,r,sigma,T,q", CONTRACTS)
def test_put_call_parity(S, K, r, sigma, T, q):
    call = bs_call_price(S, K, r, sigma, T, q)
    put = bs_put_price(S, K, r, sigma, T, q)
    lhs = call - put
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert lhs == pytest.approx(rhs, abs=1e-10)


# ---------------------------------------------------------------------------
# 2. No-arbitrage bounds
#    Call:  max(S e^{-qT} - K e^{-rT}, 0) <= C <= S e^{-qT}
#    Put:   max(K e^{-rT} - S e^{-qT}, 0) <= P <= K e^{-rT}
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("S,K,r,sigma,T,q", CONTRACTS)
def test_call_within_arbitrage_bounds(S, K, r, sigma, T, q):
    call = bs_call_price(S, K, r, sigma, T, q)
    fwd_S = S * np.exp(-q * T)
    pv_K = K * np.exp(-r * T)
    lower = max(fwd_S - pv_K, 0.0)
    upper = fwd_S
    assert lower - 1e-10 <= call <= upper + 1e-10


@pytest.mark.parametrize("S,K,r,sigma,T,q", CONTRACTS)
def test_put_within_arbitrage_bounds(S, K, r, sigma, T, q):
    put = bs_put_price(S, K, r, sigma, T, q)
    fwd_S = S * np.exp(-q * T)
    pv_K = K * np.exp(-r * T)
    lower = max(pv_K - fwd_S, 0.0)
    upper = pv_K
    assert lower - 1e-10 <= put <= upper + 1e-10


# ---------------------------------------------------------------------------
# 3. Reference values (textbook contract S=K=100, r=5%, sigma=20%, T=1, q=0)
# ---------------------------------------------------------------------------
def test_reference_call_value():
    assert bs_call_price(100, 100, 0.05, 0.20, 1.0) == pytest.approx(10.450583, abs=1e-5)


def test_reference_put_value():
    assert bs_put_price(100, 100, 0.05, 0.20, 1.0) == pytest.approx(5.573526, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. Limiting behaviour (the "physics" of the price)
# ---------------------------------------------------------------------------
def test_at_expiry_call_equals_intrinsic():
    # As T -> 0 the call collapses to its payoff max(S - K, 0).
    itm = bs_call_price(120, 100, 0.05, 0.20, 1e-9)
    otm = bs_call_price(80, 100, 0.05, 0.20, 1e-9)
    assert itm == pytest.approx(20.0, abs=1e-4)
    assert otm == pytest.approx(0.0, abs=1e-4)


def test_zero_vol_call_is_discounted_intrinsic():
    # With sigma -> 0 the stock grows deterministically at the risk-free rate,
    # so a call is just the discounted intrinsic value of the forward.
    S, K, r, T = 100.0, 100.0, 0.05, 1.0
    price = bs_call_price(S, K, r, 1e-9, T)
    expected = max(S * np.exp(r * T) - K, 0.0) * np.exp(-r * T)  # = S - K e^{-rT}
    assert price == pytest.approx(expected, abs=1e-4)


def test_deep_itm_call_approaches_forward_value():
    # A very deep in-the-money call behaves like owning the forward outright.
    S, K, r, T = 1000.0, 100.0, 0.05, 1.0
    price = bs_call_price(S, K, r, 0.20, T)
    assert price == pytest.approx(S - K * np.exp(-r * T), abs=1e-2)


def test_deep_otm_call_is_worthless():
    assert bs_call_price(10, 100, 0.05, 0.20, 1.0) == pytest.approx(0.0, abs=1e-3)


def test_call_increases_with_volatility():
    # Vega is positive: more uncertainty -> more optionality -> higher price.
    low = bs_call_price(100, 100, 0.05, 0.10, 1.0)
    high = bs_call_price(100, 100, 0.05, 0.40, 1.0)
    assert high > low


def test_call_increases_with_spot():
    # Delta is positive for a call.
    assert bs_call_price(105, 100, 0.05, 0.20, 1.0) > bs_call_price(95, 100, 0.05, 0.20, 1.0)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 0.05, 0.20, 1.0, option_type="straddle")


# ---------------------------------------------------------------------------
# 5. Vectorisation: the pricer should broadcast over array inputs.
# ---------------------------------------------------------------------------
def test_vectorised_over_spot():
    spots = np.array([90.0, 100.0, 110.0])
    prices = bs_call_price(spots, 100, 0.05, 0.20, 1.0)
    assert prices.shape == spots.shape
    # Prices must be strictly increasing in spot.
    assert np.all(np.diff(prices) > 0)
    # And element 1 must match the scalar canonical value.
    assert prices[1] == pytest.approx(10.450583, abs=1e-5)
