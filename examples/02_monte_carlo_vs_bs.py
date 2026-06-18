"""
Monte Carlo vs Black-Scholes on the same contract.

Run from the project root:  python examples/02_monte_carlo_vs_bs.py

We price the canonical call (S=K=100, r=5%, sigma=20%, T=1) both ways and check
that the Black-Scholes value sits inside the Monte Carlo 95% confidence interval.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pricing.black_scholes import bs_call_price
from src.pricing.monte_carlo import mc_price

S, K, r, sigma, T, q = 100.0, 100.0, 0.05, 0.20, 1.0, 0.0

bs = bs_call_price(S, K, r, sigma, T, q)
mc = mc_price(S, K, r, sigma, T, q, option_type="call", n_sims=200_000, seed=42)

inside = mc.ci_low <= bs <= mc.ci_high

print("Monte Carlo vs Black-Scholes — European call")
print("=" * 52)
print(f"  Black-Scholes (exact)   = {bs:.6f}")
print(f"  Monte Carlo  ({mc.n_sims:,} paths)")
print(f"      estimate            = {mc.price:.6f}")
print(f"      std error           = {mc.std_error:.6f}")
print(f"      {mc.confidence:.0%} CI               = [{mc.ci_low:.6f}, {mc.ci_high:.6f}]")
print("-" * 52)
print(f"  abs error vs BS         = {abs(mc.price - bs):.6f}")
print(f"  BS inside MC 95% CI?    = {'YES ' if inside else 'NO !!'}")
