"""
Generate the Monte Carlo convergence plot and save it as an interactive HTML.

Run from the project root:  python examples/03_convergence.py
Opens / writes:  examples/convergence.html
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.convergence import build_convergence_figure, running_convergence

S, K, r, sigma, T, q = 100.0, 100.0, 0.05, 0.20, 1.0, 0.0

conv = running_convergence(
    S, K, r, sigma, T, q, option_type="call",
    n_max=200_000, n_points=60, seed=42,
)

fig = build_convergence_figure(conv)
out = Path(__file__).resolve().parent / "convergence.html"
fig.write_html(str(out))

# Print a few checkpoints so you can see the band tightening in numbers too.
print("Convergence checkpoints (call, BS = %.6f)" % conv["bs"])
print("-" * 56)
print(f"{'paths':>10} {'estimate':>12} {'CI half-width':>16}")
for i in (0, len(conv["n"]) // 3, 2 * len(conv["n"]) // 3, -1):
    n = conv["n"][i]
    est = conv["estimate"][i]
    hw = 0.5 * (conv["ci_high"][i] - conv["ci_low"][i])
    print(f"{n:>10,} {est:>12.5f} {hw:>16.5f}")
print("-" * 56)
print(f"saved interactive plot -> {out}")
