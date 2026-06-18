"""
Black-Scholes analytical pricing for European options.

The Black-Scholes model gives a *closed-form* price for a European call or put:
no simulation, no iteration, just one formula evaluated once. It is our
"ground truth" that Monte Carlo will later be tested against.

What the model assumes (and where each assumption breaks in reality):

  1. The stock price follows geometric Brownian motion with CONSTANT volatility.
     -> Reality: volatility moves around (vol clustering, smiles/skews). This is
        the single biggest simplification an interviewer will probe.
  2. Returns are lognormal / prices can't go negative.
     -> Reality: real returns have fat tails and jumps (gaps on news/earnings).
  3. No arbitrage, frictionless markets: no transaction costs, you can trade
     continuously and short freely.
     -> Reality: costs, bid-ask spreads, and you can't hedge in continuous time.
  4. European exercise: the option is exercised only at expiry T, never early.
     -> Reality: many listed options are American (early exercise allowed).
  5. Constant risk-free rate r and a known continuous dividend yield q.

Notation used throughout:
  S : current (spot) price of the underlying stock
  K : strike price
  r : risk-free interest rate (continuously compounded, annualised)
  q : continuous dividend yield (annualised); 0 for a non-dividend stock
  sigma : volatility of the underlying's returns (annualised)
  T : time to expiry in years
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def d1_d2(S, K, r, sigma, T, q=0.0):
    """Return the two intermediate quantities d1 and d2 used everywhere.

    d1 and d2 are the heart of the formula. Loosely:

      d1 = [ ln(S/K) + (r - q + sigma^2 / 2) * T ] / (sigma * sqrt(T))
      d2 = d1 - sigma * sqrt(T)

    Intuition: ln(S/K) measures how far in- or out-of-the-money we are. The
    drift term (r - q + sigma^2/2)*T nudges that for the risk-free growth of the
    forward price, and we standardise by the total volatility sigma*sqrt(T) so
    d1 and d2 come out as "number of standard deviations" — which is exactly why
    we then feed them into the normal CDF N(.).
    """
    S, K, r, sigma, T, q = map(np.asarray, (S, K, r, sigma, T, q))
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol
    d2 = d1 - vol
    return d1, d2


def bs_price(S, K, r, sigma, T, q=0.0, option_type="call"):
    """Black-Scholes price of a European call or put.

    Call:  C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    Put:   P = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

    Reading the call formula left to right:
      - S e^{-qT} N(d1) : the expected value of *receiving the stock*, but only
        in the scenarios where you end up exercising. N(d1) is (close to) the
        delta-weighted probability of finishing in the money.
      - K e^{-rT} N(d2) : the expected cost of *paying the strike*, discounted to
        today, weighted by N(d2) = the genuine risk-neutral probability the
        option finishes in the money.
      The price is the difference: what you expect to gain minus what you pay.

    Parameters
    ----------
    S, K, r, sigma, T, q : floats or array-likes (broadcastable)
    option_type : {"call", "put"}

    Returns
    -------
    float or np.ndarray : the option's fair present value.
    """
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    disc_S = np.asarray(S) * np.exp(-np.asarray(q) * np.asarray(T))
    disc_K = np.asarray(K) * np.exp(-np.asarray(r) * np.asarray(T))

    if option_type == "call":
        price = disc_S * norm.cdf(d1) - disc_K * norm.cdf(d2)
    else:  # put
        price = disc_K * norm.cdf(-d2) - disc_S * norm.cdf(-d1)

    # Return a plain float when the inputs were scalars (nicer for printing).
    return price.item() if np.ndim(price) == 0 else price


def bs_call_price(S, K, r, sigma, T, q=0.0):
    """Convenience wrapper: Black-Scholes European call price."""
    return bs_price(S, K, r, sigma, T, q, option_type="call")


def bs_put_price(S, K, r, sigma, T, q=0.0):
    """Convenience wrapper: Black-Scholes European put price."""
    return bs_price(S, K, r, sigma, T, q, option_type="put")
