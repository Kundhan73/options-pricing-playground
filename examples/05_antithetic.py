"""
Variance reduction with antithetic variates.

Run from the project root:  python examples/05_antithetic.py

Idea: for every random draw Z we also use its mirror image -Z. Because a payoff
based on Z and one based on -Z are negatively correlated, averaging them cancels
a chunk of the sampling noise. The estimator stays unbiased but its variance
drops -- so the confidence interval is tighter for the SAME number of paths,
which is the same as needing fewer paths for a target accuracy.

We price the canonical call both ways at equal path counts and compare the
standard error (and the resulting CI width).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pricing.black_scholes import bs_call_price
from src.pricing.monte_carlo import mc_price

S, K, r, sigma, T, q = 100.0, 100.0, 0.05, 0.20, 1.0, 0.0
n_sims, seed = 200_000, 42

bs = bs_call_price(S, K, r, sigma, T, q)
plain = mc_price(S, K, r, sigma, T, q, "call", n_sims=n_sims, seed=seed, antithetic=False)
anti = mc_price(S, K, r, sigma, T, q, "call", n_sims=n_sims, seed=seed, antithetic=True)

var_ratio = (plain.std_error / anti.std_error) ** 2

print("Antithetic variates — variance reduction")
print("=" * 56)
print(f"  Black-Scholes (exact)         = {bs:.6f}")
print(f"  paths (each method)           = {n_sims:,}")
print("-" * 56)
print(f"  {'':14}{'plain':>14}{'antithetic':>16}")
print(f"  {'estimate':14}{plain.price:>14.6f}{anti.price:>16.6f}")
print(f"  {'std error':14}{plain.std_error:>14.6f}{anti.std_error:>16.6f}")
print(f"  {'CI half-width':14}{plain.half_width:>14.6f}{anti.half_width:>16.6f}")
print("-" * 56)
print(f"  variance reduction factor     = {var_ratio:.2f}x")
print(f"  (same accuracy needs ~{var_ratio:.1f}x fewer paths)")
