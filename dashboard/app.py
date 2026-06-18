"""
Options Pricing Playground — interactive Streamlit dashboard.

Run from the project root:
    streamlit run dashboard/app.py

Drag the sliders for spot, strike, rate, volatility, time, and dividend yield
and watch the Black-Scholes price, the Monte Carlo estimate (with confidence
interval), the Greeks, and the convergence plot all update live.
"""

import sys
from pathlib import Path

# Make `src` importable when Streamlit runs this file.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.convergence import build_convergence_figure, running_convergence
from src.pricing.black_scholes import bs_price
from src.pricing.greeks import all_greeks
from src.pricing.monte_carlo import mc_price

st.set_page_config(page_title="Options Pricing Playground", layout="wide")

st.title("Options Pricing Playground")
st.caption(
    "Black-Scholes (closed form) vs Monte Carlo (simulation) for a European "
    "option — watch the two methods agree."
)

# --- Sidebar: the contract -------------------------------------------------
with st.sidebar:
    st.header("Contract")
    option_type = st.radio("Option type", ["call", "put"], horizontal=True)
    S = st.slider("Spot price  S", 1.0, 300.0, 100.0, 1.0)
    K = st.slider("Strike  K", 1.0, 300.0, 100.0, 1.0)
    sigma = st.slider("Volatility  σ", 0.01, 1.00, 0.20, 0.01)
    T = st.slider("Time to expiry  T (years)", 0.01, 5.0, 1.0, 0.01)
    r = st.slider("Risk-free rate  r", 0.00, 0.20, 0.05, 0.005)
    q = st.slider("Dividend yield  q", 0.00, 0.20, 0.00, 0.005)

    st.header("Monte Carlo")
    n_sims = st.select_slider(
        "Simulated paths",
        options=[10_000, 50_000, 100_000, 200_000, 500_000, 1_000_000],
        value=200_000,
    )
    seed = st.number_input("Random seed", value=42, step=1)

# --- Prices ----------------------------------------------------------------
bs = bs_price(S, K, r, sigma, T, q, option_type=option_type)
mc = mc_price(S, K, r, sigma, T, q, option_type, n_sims=int(n_sims), seed=int(seed))
inside = mc.ci_low <= bs <= mc.ci_high

c1, c2, c3 = st.columns(3)
c1.metric("Black-Scholes price", f"{bs:.4f}")
c2.metric(
    f"Monte Carlo ({int(n_sims):,} paths)",
    f"{mc.price:.4f}",
    delta=f"± {mc.half_width:.4f} (95% CI)",
    delta_color="off",
)
c3.metric(
    "BS inside MC 95% CI?",
    "yes" if inside else "no",
    delta=f"abs error {abs(mc.price - bs):.4f}",
    delta_color="off",
)

# --- Greeks ----------------------------------------------------------------
st.subheader("Greeks")
st.caption("Trader units: vega per 1% vol, rho per 1% rate, theta per calendar day.")
g = all_greeks(S, K, r, sigma, T, q, option_type)
gc = st.columns(5)
gc[0].metric("Delta", f"{g.delta:+.4f}")
gc[1].metric("Gamma", f"{g.gamma:+.4f}")
gc[2].metric("Vega (1%)", f"{g.vega / 100:+.4f}")
gc[3].metric("Theta (day)", f"{g.theta / 365:+.4f}")
gc[4].metric("Rho (1%)", f"{g.rho / 100:+.4f}")

# --- Convergence plot ------------------------------------------------------
st.subheader("Monte Carlo convergence to Black-Scholes")


@st.cache_data(show_spinner=False)
def _convergence(S, K, r, sigma, T, q, option_type, n_max, seed):
    return running_convergence(
        S, K, r, sigma, T, q, option_type=option_type,
        n_max=int(n_max), n_points=60, seed=int(seed),
    )


conv = _convergence(S, K, r, sigma, T, q, option_type, n_sims, seed)
st.plotly_chart(build_convergence_figure(conv), use_container_width=True)

with st.expander("What am I looking at?"):
    st.markdown(
        """
- **Blue line** — the running Monte Carlo estimate as paths accumulate.
- **Shaded band** — the 95% confidence interval; it narrows like 1/√n.
- **Red dashed line** — the exact Black-Scholes price.

The estimate is *unbiased but noisy*: it crosses and re-crosses the red line,
and the scatter tightens as paths grow rather than drifting to one side. We
simulate the stock under the **risk-neutral drift** (r − q), not the real-world
expected return — that's what makes the two methods land on the same number.
        """
    )
