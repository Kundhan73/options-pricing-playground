"""
Render the convergence plot as a static PNG for the README (matplotlib).

Run from the project root:  python examples/make_readme_plot.py
Writes:  assets/convergence.png

We use matplotlib here (not Plotly) purely for the static image, because a PNG
embeds cleanly in a GitHub README. The interactive Plotly version lives in the
dashboard and in examples/03_convergence.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

from src.convergence import running_convergence

conv = running_convergence(100, 100, 0.05, 0.20, 1.0, 0.0, "call", n_max=200_000, n_points=60, seed=42)

fig, ax = plt.subplots(figsize=(9, 4.8), dpi=110)
ax.fill_between(conv["n"], conv["ci_low"], conv["ci_high"], color="#378ADD", alpha=0.20, label="95% confidence band")
ax.plot(conv["n"], conv["estimate"], color="#185FA5", lw=2, label="Monte Carlo estimate")
ax.axhline(conv["bs"], color="#E24B4A", lw=2, ls="--", label=f"Black-Scholes = {conv['bs']:.4f}")
ax.set_xscale("log")
ax.set_xlabel("Number of simulated paths (log scale)")
ax.set_ylabel("Option price")
ax.set_title("Monte Carlo convergence to Black-Scholes (European call)")
ax.legend(loc="lower right", frameon=False)
ax.grid(True, which="both", alpha=0.15)
fig.tight_layout()

out = Path(__file__).resolve().parent.parent / "assets" / "convergence.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print(f"saved {out}")
