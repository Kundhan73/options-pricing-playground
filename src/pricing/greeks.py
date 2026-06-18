"""
Analytical Black-Scholes Greeks for European options.

The Greeks are the option price's *sensitivities* -- the partial derivatives of
the price with respect to each input. They tell a trader how their position will
move and how to hedge it. We compute them in closed form (exact, instant, no
Monte Carlo noise) by differentiating the Black-Scholes formula.

Intuition for each (for a long option):

  delta = dPrice/dSpot
      How much the option moves per $1 move in the stock. Also the number of
      shares to hold to hedge. Call delta is in (0, 1); put delta in (-1, 0).

  gamma = d(delta)/dSpot = d2Price/dSpot2
      How fast delta itself changes. High gamma = delta is twitchy = you must
      re-hedge often. Same for calls and puts. Peaks at-the-money near expiry.

  vega = dPrice/dVol
      Sensitivity to volatility. Long options are always long vega (more
      uncertainty -> more optionality -> higher price). Same for calls and puts.

  theta = dPrice/d(calendar time)  (i.e. -dPrice/dT)
      "Time decay." Usually negative for long options: each day that passes,
      with nothing else moving, the option is worth a little less.

  rho = dPrice/dRate
      Sensitivity to the risk-free rate. Calls gain value as rates rise; puts
      lose value.

Reporting conventions (IMPORTANT for an interview):
  These functions return the RAW partial derivatives (per 1.0 unit change):
    - vega  is per 1.00 (i.e. 100 vol points) change in sigma
    - rho   is per 1.00 (i.e. 100 bps) change in r
    - theta is per 1.0 YEAR
  Trading desks usually quote vega and rho per 1% (divide by 100) and theta per
  calendar day (divide by 365). We keep raw units here so they match the
  finite-difference checks exactly; the dashboard can rescale for display.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from src.pricing.black_scholes import d1_d2


@dataclass
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def delta(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/dSpot.  Call: e^{-qT} N(d1).  Put: -e^{-qT} N(-d1)."""
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    disc_q = np.exp(-q * T)
    if option_type.lower() == "call":
        return disc_q * norm.cdf(d1)
    return -disc_q * norm.cdf(-d1)


def gamma(S, K, r, sigma, T, q=0.0):
    """d2Price/dSpot2 = e^{-qT} n(d1) / (S sigma sqrt(T)).  Same for call/put."""
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, r, sigma, T, q=0.0):
    """dPrice/dVol = S e^{-qT} n(d1) sqrt(T).  Same for call/put. Per 1.0 vol."""
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def theta(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/d(calendar time), per YEAR. Combines the decay of optionality with
    the carry on the strike and the dividend on the stock."""
    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)
    # The term shared by calls and puts: erosion of time value.
    decay = -disc_q * S * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    if option_type.lower() == "call":
        return decay - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
    return decay + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)


def rho(S, K, r, sigma, T, q=0.0, option_type="call"):
    """dPrice/dRate, per 1.0 rate.  Call: K T e^{-rT} N(d2). Put: -K T e^{-rT} N(-d2)."""
    _, d2 = d1_d2(S, K, r, sigma, T, q)
    disc_r = np.exp(-r * T)
    if option_type.lower() == "call":
        return K * T * disc_r * norm.cdf(d2)
    return -K * T * disc_r * norm.cdf(-d2)


def all_greeks(S, K, r, sigma, T, q=0.0, option_type="call"):
    """Return all five Greeks bundled in a Greeks dataclass."""
    return Greeks(
        delta=float(delta(S, K, r, sigma, T, q, option_type)),
        gamma=float(gamma(S, K, r, sigma, T, q)),
        vega=float(vega(S, K, r, sigma, T, q)),
        theta=float(theta(S, K, r, sigma, T, q, option_type)),
        rho=float(rho(S, K, r, sigma, T, q, option_type)),
    )
