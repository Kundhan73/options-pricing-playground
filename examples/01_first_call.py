"""
First example: price a single European call with Black-Scholes.

Run from the project root:  python examples/01_first_call.py

We use a textbook-standard contract so the numbers are easy to verify against
any reference (Hull, an online BS calculator, etc.):

    Spot  S     = 100      (stock trades at $100 today)
    Strike K    = 100      (at-the-money: strike equals spot)
    Rate  r     = 5%       (risk-free, continuously compounded)
    Vol   sigma = 20%      (annualised volatility)
    Time  T     = 1.0      (one year to expiry)
    Div   q     = 0%       (non-dividend-paying stock)
"""

import sys
from pathlib import Path

# Make `src` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import norm

from src.pricing.black_scholes import bs_call_price, bs_put_price, d1_d2

# --- The contract ---------------------------------------------------------
S, K, r, sigma, T, q = 100.0, 100.0, 0.05, 0.20, 1.0, 0.0

# --- Intermediate quantities (so the formula isn't a black box) ------------
d1, d2 = d1_d2(S, K, r, sigma, T, q)
call = bs_call_price(S, K, r, sigma, T, q)
put = bs_put_price(S, K, r, sigma, T, q)

print("Black-Scholes — single European call")
print("=" * 44)
print(f"  S={S}  K={K}  r={r:.0%}  sigma={sigma:.0%}  T={T}  q={q:.0%}")
print("-" * 44)
print(f"  d1            = {float(d1): .6f}")
print(f"  d2            = {float(d2): .6f}")
print(f"  N(d1)         = {norm.cdf(d1): .6f}   (~ delta of the call)")
print(f"  N(d2)         = {norm.cdf(d2): .6f}   (risk-neutral P[finish ITM])")
print("-" * 44)
print(f"  CALL price    = {call: .6f}")
print(f"  PUT  price    = {put: .6f}")
