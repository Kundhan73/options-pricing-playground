"""
Monte Carlo pricing for European options under risk-neutral GBM.

The idea in one sentence: simulate many possible terminal stock prices, compute
the option payoff in each, average them, and discount back to today.

    price  ~=  e^{-rT} * mean( payoff(S_T) )

Two modelling choices are baked in here, both worth defending:

1. RISK-NEUTRAL DRIFT (r), not the real-world expected return (mu).
   We simulate the stock growing at the risk-free rate r (minus dividend yield
   q), NOT at whatever return we think the stock will really earn. Why? Because
   an option can be replicated by continuously hedging the stock with a bond, so
   by no-arbitrage its price equals the cost of that replicating portfolio --
   which depends on r alone. Pricing happens in the "risk-neutral measure" where
   every asset drifts at r. Using the real-world mu would give an internally
   inconsistent price you could arbitrage against. This is the single most
   important conceptual point in the whole project.

2. SINGLE-STEP EXACT simulation, not a multi-step discretised path.
   GBM has a closed-form solution for the terminal price:

       S_T = S * exp( (r - q - 0.5*sigma^2) * T  +  sigma * sqrt(T) * Z )

   with Z ~ Normal(0, 1). A European payoff depends ONLY on S_T, so we jump
   straight to expiry. This is *exact* -- no time-discretisation error -- and
   fast. (Multi-step paths only matter for path-dependent payoffs like Asian or
   barrier options.)

The -0.5*sigma^2 term is the "Ito correction": the log of the price drifts at
(r - q - sigma^2/2) even though the price itself drifts at (r - q). It's there
so that E[S_T] = S * e^{(r-q)T} exactly -- the forward price -- as no-arbitrage
requires.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class MCResult:
    """Outcome of a Monte Carlo pricing run.

    price      : the MC estimate (discounted mean payoff).
    std_error  : standard error of that estimate = sample_std / sqrt(n).
    ci_low/high: confidence interval bounds for the *true* price.
    n_sims     : number of simulated paths.
    confidence : confidence level used for the interval (e.g. 0.95).
    """

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_sims: int
    confidence: float

    @property
    def half_width(self) -> float:
        """Half the width of the confidence interval (the +/- you'd quote)."""
        return 0.5 * (self.ci_high - self.ci_low)


def simulate_terminal_prices(S, r, sigma, T, n_sims, q=0.0, rng=None, antithetic=False):
    """Draw n_sims terminal prices S_T under the risk-neutral GBM solution.

    If antithetic=True, each normal draw Z is paired with -Z. This is a
    variance-reduction trick: Z and -Z are negatively correlated, so their
    payoffs partly cancel out the sampling noise, tightening the estimate for
    the same number of draws. (n_sims is rounded down to an even number here.)
    """
    rng = np.random.default_rng() if rng is None else rng
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)

    if antithetic:
        half = n_sims // 2
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])  # mirror each draw
    else:
        z = rng.standard_normal(n_sims)

    return S * np.exp(drift + vol * z)


def mc_price(
    S, K, r, sigma, T, q=0.0, option_type="call",
    n_sims=100_000, seed=None, confidence=0.95, antithetic=False,
):
    """Monte Carlo price of a European option, with a confidence interval.

    The confidence interval comes from the Central Limit Theorem: the estimate
    is a sample mean of n_sims iid discounted payoffs, so it is approximately
    Normal with standard error = sample_std / sqrt(n). A (1 - alpha) interval is

        estimate  +/-  z_{alpha/2} * std_error

    This interval is the honest statement "the true price is very likely in
    here." Our key validation will be that the Black-Scholes value lands inside
    it -- and that the interval shrinks like 1/sqrt(n) as we add paths.

    Note: when antithetic=True the paired draws are NOT independent, so we
    compute the standard error over the n_sims/2 *pair averages*, which are iid.
    That is the statistically correct way to report the (smaller) error.
    """
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    rng = np.random.default_rng(seed)
    S_T = simulate_terminal_prices(S, r, sigma, T, n_sims, q=q, rng=rng, antithetic=antithetic)

    if option_type == "call":
        payoff = np.maximum(S_T - K, 0.0)
    else:
        payoff = np.maximum(K - S_T, 0.0)

    discounted = np.exp(-r * T) * payoff

    if antithetic:
        # Average within each antithetic pair -> iid samples to estimate error.
        half = len(discounted) // 2
        samples = 0.5 * (discounted[:half] + discounted[half:])
    else:
        samples = discounted

    estimate = samples.mean()
    std_error = samples.std(ddof=1) / np.sqrt(len(samples))

    z = norm.ppf(0.5 + confidence / 2.0)  # e.g. 1.96 for 95%
    ci_low = estimate - z * std_error
    ci_high = estimate + z * std_error

    return MCResult(
        price=float(estimate),
        std_error=float(std_error),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_sims=n_sims,
        confidence=confidence,
    )
