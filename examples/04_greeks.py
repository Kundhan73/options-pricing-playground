"""
Print the Greeks for the canonical call and put.

Run from the project root:  python examples/04_greeks.py

Shows both the raw partial derivatives and the trader-friendly scaled units
(vega and rho per 1%, theta per calendar day).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pricing.greeks import all_greeks

S, K, r, sigma, T, q = 100.0, 100.0, 0.05, 0.20, 1.0, 0.0

for ot in ("call", "put"):
    g = all_greeks(S, K, r, sigma, T, q, ot)
    print(f"\n{ot.upper()}  (S={S} K={K} r={r:.0%} sigma={sigma:.0%} T={T})")
    print("-" * 52)
    print(f"  delta = {g.delta:+.5f}   (per $1 of spot)")
    print(f"  gamma = {g.gamma:+.5f}   (per $1 of spot)")
    print(f"  vega  = {g.vega:+.5f}   raw  ->  {g.vega/100:+.5f} per 1% vol")
    print(f"  theta = {g.theta:+.5f}   /yr  ->  {g.theta/365:+.5f} per day")
    print(f"  rho   = {g.rho:+.5f}   raw  ->  {g.rho/100:+.5f} per 1% rate")
