# Options Pricing Playground

> What is a fair price for an option on a stock — and how do two completely
> different methods arrive at the same number?

This project prices a European option two independent ways and shows them agree:

1. **Black-Scholes** — the closed-form analytical price.
2. **Monte Carlo** — simulate thousands of random stock-price paths, take the
   discounted average payoff.

The payoff is watching the noisy Monte Carlo estimate converge onto the exact
Black-Scholes line as the number of simulations grows.

![Monte Carlo converging to Black-Scholes](assets/convergence.png)

---

## The one idea everything rests on: risk-neutral pricing

A European **call** is the right (not obligation) to buy a stock at a fixed
strike `K` at expiry `T`. Its payoff is `max(S_T − K, 0)`. A **put** is the
right to sell: `max(K − S_T, 0)`.

The naive instinct is to simulate where the stock *probably* goes (using its
real-world expected return), average the payoff, and discount. **That is wrong.**
The fair price does not depend on the stock's real-world drift `μ` — it depends
on the **risk-free rate** `r`.

Why: an option can be **replicated** by continuously trading the underlying
stock and a bond (the delta-hedging argument). Because you can build a portfolio
that exactly mimics the option's payoff, no-arbitrage forces the option to cost
the same as that replicating portfolio — and that cost is governed by `r`, not
by anyone's opinion of how fast the stock will grow. Formally, we price in the
**risk-neutral measure**, a probability world where every asset drifts at `r`.

Both methods bake this in. Black-Scholes has `r` in the formula; Monte Carlo
simulates the stock drifting at `r − q`. This is the single most important
concept in the project, and the reason the two methods land on the same price.

---

## Method 1 — Black-Scholes (closed form)

```
Call:  C = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)
Put:   P = K·e^(−rT)·N(−d2) − S·e^(−qT)·N(−d1)

d1 = [ ln(S/K) + (r − q + σ²/2)·T ] / (σ·√T)
d2 = d1 − σ·√T
```

where `N(·)` is the standard normal CDF, and:

| Symbol | Meaning |
|--------|---------|
| `S` | current (spot) price of the underlying |
| `K` | strike price |
| `r` | risk-free rate (continuously compounded, annualised) |
| `q` | continuous dividend yield (annualised) |
| `σ` | volatility of the underlying's returns (annualised) |
| `T` | time to expiry, in years |

**Reading the call formula.** Think of two competing pieces:

- `S·e^(−qT)·N(d1)` — the present value of *receiving the stock*, but only in the
  worlds where you exercise.
- `K·e^(−rT)·N(d2)` — the present value of *paying the strike*, discounted to
  today and weighted by the probability you actually pay it.

The price is the gap between them. `N(d2)` is the genuine **risk-neutral
probability the option finishes in the money**; `N(d1)` is the call's **delta**
(probability-and-magnitude-weighted exposure), which is why `N(d1) > N(d2)`.

For the canonical contract `S=K=100, r=5%, σ=20%, T=1, q=0`: **call = 10.4506,
put = 5.5735**.

---

## Method 2 — Monte Carlo (simulation)

```
price  ≈  e^(−rT) · mean( payoff(S_T) )
```

Two modelling choices, both deliberate:

**1. Risk-neutral drift `r − q`, not the real return `μ`.** (See above — this is
what makes the price arbitrage-free.)

**2. Single-step exact simulation.** Geometric Brownian motion has a closed-form
solution for the terminal price:

```
S_T = S · exp( (r − q − σ²/2)·T  +  σ·√T·Z ),   Z ~ Normal(0, 1)
```

A European payoff depends *only* on `S_T`, so we jump straight to expiry — this
is **exact** (no time-discretisation error) and fast. Multi-step paths are only
needed for path-dependent options (Asian, barrier).

The `−σ²/2` term is the **Itô correction**: the log-price drifts at `r − q − σ²/2`
even though the price itself drifts at `r − q`. It keeps `E[S_T] = S·e^((r−q)T)`
(the forward price) exactly, as no-arbitrage requires.

**Confidence interval.** The estimate is a sample mean of `n` iid discounted
payoffs, so by the Central Limit Theorem the standard error is
`sample_std / √n`, and the 95% interval is `estimate ± 1.96·SE`. The error
shrinks like **1/√n** — to halve it you need 4× the paths. That slow convergence
is Monte Carlo's defining trade-off (and the motivation for variance reduction
below).

---

## The Greeks (analytical)

The price's sensitivities, computed in closed form by differentiating
Black-Scholes:

| Greek | Definition | Intuition |
|-------|-----------|-----------|
| **delta** | ∂Price/∂S | shares to hold to hedge; call ∈ (0,1), put ∈ (−1,0) |
| **gamma** | ∂²Price/∂S² | how fast delta moves; same for call & put |
| **vega** | ∂Price/∂σ | sensitivity to volatility; long options are long vega |
| **theta** | ∂Price/∂(time) | time decay; usually negative for long options |
| **rho** | ∂Price/∂r | rate sensitivity; calls +, puts − |

For the canonical call: delta `+0.637`, gamma `+0.019`, vega `+0.375` (per 1%),
theta `−0.018` (per day), rho `+0.532` (per 1%). Several of these cross-check the
price directly — e.g. `N(d1) = 0.637` *is* the delta, and `K·e^(−rT)·N(d2) = 53.23`
*is* the raw rho.

---

## Validation — how I know it's correct

`pytest` — **64 tests, all passing**. Organised by *kind of truth*, strongest
first:

| Check | What it proves |
|-------|----------------|
| **Put-call parity** | `C − P = S·e^(−qT) − K·e^(−rT)` to 1e−10. **Model-free** — holds for any arbitrage-free prices, doesn't trust Black-Scholes at all. |
| **No-arbitrage bounds** | price stays inside `[intrinsic, underlying]`. |
| **Reference values** | exact match to textbook 10.4506 / 5.5735. |
| **Limiting behaviour** | `T→0` → intrinsic payoff; `σ→0` → discounted forward; deep ITM → forward; monotonicity (vega>0, delta>0). |
| **MC agrees with BS** | the Black-Scholes price lands inside the Monte Carlo 95% CI; SE shrinks like 1/√n. |
| **Greeks vs finite differences** | every analytic Greek matches a central "bump-and-reprice" slope to ~6 dp — catches sign/typo errors. |

```bash
pytest -q
```

---

## Stretch — antithetic variates (variance reduction)

For every random draw `Z` we also use its mirror `−Z`. Payoffs from `Z` and `−Z`
are negatively correlated, so averaging them cancels sampling noise. The
estimator stays unbiased but its variance drops — a **tighter CI for the same
number of paths**.

Result on the canonical call at 200,000 paths:

| | plain | antithetic |
|--|------:|-----------:|
| CI half-width | 0.0649 | 0.0459 |
| variance reduction | — | **≈ 2.0×** |

A 2× variance reduction means the same accuracy needs roughly half the paths.

---

## Assumptions & honest limitations

Black-Scholes is elegant because it assumes a lot. Where each assumption breaks:

1. **Constant volatility** — the biggest simplification. Real volatility moves
   (clustering) and varies by strike/expiry (the **volatility smile/skew**). A
   single `σ` cannot fit a real option chain.
2. **Lognormal returns / no jumps** — real returns have **fat tails** and gap on
   news. The model underprices far out-of-the-money options as a result.
3. **Frictionless, continuous hedging** — no transaction costs, infinite
   liquidity, continuous trading. Real hedging is discrete and costly.
4. **European exercise** — no early exercise. Many listed options are American.
5. **Constant `r` and known `q`** — both move in reality.

These are exactly the things an interviewer will probe. The model is a baseline
and a common language (quoting prices as implied volatility), not the last word —
extensions like local/stochastic volatility and jump-diffusion exist to relax
assumptions 1 and 2.

---

## Project layout

```
src/pricing/black_scholes.py   Closed-form call & put (+ d1/d2), dividends
src/pricing/monte_carlo.py     GBM simulation, CI, antithetic variates
src/pricing/greeks.py          Analytical delta/gamma/vega/theta/rho
src/convergence.py             Running MC estimate + Plotly figure
dashboard/app.py               Interactive Streamlit dashboard
examples/                      01 call · 02 MC vs BS · 03 convergence ·
                               04 Greeks · 05 antithetic · make_readme_plot
tests/                         64 pytest checks (BS · MC · Greeks)
```

## Running it

```bash
pip install -r requirements.txt

# Worked examples
python examples/01_first_call.py
python examples/02_monte_carlo_vs_bs.py
python examples/03_convergence.py        # writes interactive convergence.html
python examples/04_greeks.py
python examples/05_antithetic.py

# Tests
pytest -q

# Interactive dashboard
streamlit run dashboard/app.py
```
