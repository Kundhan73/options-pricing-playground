"""
Monte Carlo convergence demonstration.

The centrepiece visual of the project: as we accumulate simulated paths, the
running Monte Carlo estimate wanders toward the exact Black-Scholes price, and
its confidence band narrows like 1/sqrt(n). This module computes that running
estimate and builds the Plotly figure (reused by both the example script and
the Streamlit dashboard).

How the "single growing run" works:
  - We draw ONE big batch of discounted payoffs.
  - We then look at the running mean using the first k of them, for a series of
    checkpoints k = 100, ..., n_max (log-spaced so the early, jumpy part is
    well sampled).
  - At each checkpoint the running standard error is sample_std(first k)/sqrt(k),
    giving a confidence band that visibly tightens as k grows.

This reuses the SAME draws across checkpoints, so the curve is one coherent
"as more evidence arrives" story rather than independent reruns.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from src.pricing.black_scholes import bs_price
from src.pricing.monte_carlo import simulate_terminal_prices


def running_convergence(
    S, K, r, sigma, T, q=0.0, option_type="call",
    n_max=200_000, n_points=60, seed=None, confidence=0.95, antithetic=False,
):
    """Compute the running MC estimate + CI band at log-spaced checkpoints.

    Returns a dict of numpy arrays: n, estimate, ci_low, ci_high, plus the
    scalar `bs` reference price.
    """
    option_type = option_type.lower()
    rng = np.random.default_rng(seed)

    S_T = simulate_terminal_prices(S, r, sigma, T, n_max, q=q, rng=rng, antithetic=antithetic)
    if option_type == "call":
        payoff = np.maximum(S_T - K, 0.0)
    else:
        payoff = np.maximum(K - S_T, 0.0)
    discounted = np.exp(-r * T) * payoff

    # The iid unit is the antithetic pair-average when antithetic=True.
    if antithetic:
        half = len(discounted) // 2
        samples = 0.5 * (discounted[:half] + discounted[half:])
    else:
        samples = discounted

    n_total = len(samples)
    # Running mean and running (sample) standard deviation, vectorised.
    csum = np.cumsum(samples)
    csum_sq = np.cumsum(samples**2)
    idx = np.arange(1, n_total + 1)
    running_mean = csum / idx
    # sample variance = (sum_sq - n*mean^2) / (n - 1); guard n=1.
    running_var = np.where(idx > 1, (csum_sq - idx * running_mean**2) / np.maximum(idx - 1, 1), 0.0)
    running_se = np.sqrt(np.maximum(running_var, 0.0) / idx)

    # Log-spaced checkpoints (at least 100 samples in, up to n_total).
    checkpoints = np.unique(
        np.logspace(np.log10(100), np.log10(n_total), n_points).astype(int)
    )
    checkpoints = checkpoints[checkpoints >= 2]

    z = norm.ppf(0.5 + confidence / 2.0)
    est = running_mean[checkpoints - 1]
    se = running_se[checkpoints - 1]

    bs = bs_price(S, K, r, sigma, T, q, option_type=option_type)

    # The plotted n counts underlying paths, not pair-averages.
    plotted_n = checkpoints * (2 if antithetic else 1)

    return {
        "n": plotted_n,
        "estimate": est,
        "ci_low": est - z * se,
        "ci_high": est + z * se,
        "bs": float(bs),
        "confidence": confidence,
    }


def build_convergence_figure(conv, title="Monte Carlo convergence to Black-Scholes"):
    """Build a Plotly figure from a running_convergence() result dict."""
    import plotly.graph_objects as go

    n = conv["n"]
    fig = go.Figure()

    # Confidence band (upper then lower with fill between).
    fig.add_trace(go.Scatter(
        x=n, y=conv["ci_high"], mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=n, y=conv["ci_low"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(31,119,180,0.20)",
        name=f"{conv['confidence']:.0%} confidence band",
    ))
    # Running MC estimate.
    fig.add_trace(go.Scatter(
        x=n, y=conv["estimate"], mode="lines",
        line=dict(color="rgb(31,119,180)", width=2), name="Monte Carlo estimate",
    ))
    # Exact Black-Scholes reference line.
    fig.add_hline(
        y=conv["bs"], line=dict(color="crimson", width=2, dash="dash"),
        annotation_text=f"Black-Scholes = {conv['bs']:.4f}", annotation_position="top right",
    )

    fig.update_layout(
        title=title,
        xaxis_title="Number of simulated paths (log scale)",
        yaxis_title="Option price",
        xaxis_type="log",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig
