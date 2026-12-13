"""Agent-based market with option dealers who delta-hedge.

The simulation is vectorised over replications: every array has a leading
axis of length R, one entry per random seed. Replication i depends only on
seeds[i], so the same seed gives the same Heston path, noise orders and agent
parameters in every configuration (common random numbers).

Matching: linear price impact. All orders of step t are netted, and the log
price moves by the net order divided by the number of agents. A market maker
absorbs the imbalance at the new price. There is no order book: no spread,
no depth, no queue, no trading inside a step.
"""
from dataclasses import dataclass

import numpy as np

from .options import leland_volatility, straddle_delta, straddle_gamma, straddle_price
from .params import Params

BOOK_SIGNS = {"short": -1.0, "long": 1.0}


# Draws, draw() and heston_path(): generated with Claude (Anthropic), an AI assistant,
# when we asked how to implement per-seed draws and the Heston scheme.
@dataclass
class Draws:
    """All random inputs of R replications, generated per seed."""
    z_price: np.ndarray    # (R, T)
    z_var: np.ndarray      # (R, T)
    noise: np.ndarray      # (R, T, n_noise)
    fund_a: np.ndarray     # (R, n_fund)
    chart_c: np.ndarray    # (R, n_chart)
    chart_L: np.ndarray    # (R, n_chart)
    dealer_phase: np.ndarray  # (R, n_dealer)


def draw(params: Params, seeds) -> Draws:
    out = {k: [] for k in Draws.__dataclass_fields__}
    for s in seeds:
        g = np.random.default_rng(int(s))
        out["z_price"].append(g.standard_normal(params.T))
        out["z_var"].append(g.standard_normal(params.T))
        out["noise"].append(g.standard_normal((params.T, params.n_noise)))
        out["fund_a"].append(g.uniform(0.5, 1.5, params.n_fund))
        out["chart_c"].append(g.uniform(0.5, 1.5, params.n_chart))
        out["chart_L"].append(g.integers(params.chart_window_min, params.chart_window_max + 1, params.n_chart))
        out["dealer_phase"].append(g.integers(0, params.maturity_days, params.n_dealer))
    return Draws(**{k: np.stack(v) for k, v in out.items()})


def heston_path(params: Params, d: Draws):
    """Log fundamental value f and variance v, Euler scheme with full truncation."""
    R, T = d.z_price.shape
    dt = params.dt
    f = np.empty((R, T + 1))
    v = np.empty((R, T + 1))
    f[:, 0] = np.log(100.0)
    v[:, 0] = params.theta
    z2 = params.rho * d.z_price + np.sqrt(1 - params.rho**2) * d.z_var
    for t in range(T):
        vp = np.maximum(v[:, t], 0.0)
        f[:, t + 1] = f[:, t] + (params.mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * d.z_price[:, t]
        v[:, t + 1] = v[:, t] + params.kappa * (params.theta - vp) * dt + params.xi * np.sqrt(vp * dt) * z2[:, t]
    return f, np.maximum(v, 0.0)


def dealer_signs(params: Params) -> np.ndarray:
    """+1 for a dealer long the book, -1 for short. Neutral alternates."""
    if params.book == "neutral":
        return np.where(np.arange(params.n_dealer) % 2 == 0, -1.0, 1.0)
    return np.full(params.n_dealer, BOOK_SIGNS[params.book])


def simulate(params: Params, seeds, draws: Draws | None = None) -> dict:
    d = draws if draws is not None else draw(params, seeds)
    R = d.z_price.shape[0]
    T, N, dt = params.T, params.n_agents, params.dt
    f, v = heston_path(params, d)

    signs = dealer_signs(params)
    n_per_dealer = params.open_interest * N / params.n_dealer
    position = signs * n_per_dealer               # straddles held, (n_dealer,)
    moneyness = np.asarray(params.strikes)
    rows = np.arange(R)[:, None]

    p = np.empty((R, T + 1))
    p[:, 0] = f[:, 0]
    var_hat = np.full(R, params.theta)            # EWMA variance, annualised
    strikes = np.zeros((R, params.n_dealer, moneyness.size))
    hedge = np.zeros((R, params.n_dealer))        # shares held by each dealer
    dealer_cash = np.zeros((R, params.n_dealer))
    holdings = {k: np.zeros((R, getattr(params, f"n_{k}"))) for k in ("fund", "chart", "noise")}
    cash = {k: np.zeros_like(h) for k, h in holdings.items()}
    fund_a = params.fund_strength * d.fund_a
    chart_c = params.chart_strength * d.chart_c

    log = {name: np.empty((R, T)) for name in (
        "sigma_hat", "net_delta", "feedback", "flow_fund", "flow_chart", "flow_noise",
        "flow_dealer", "gross_dealer", "gross_fund", "gross_chart", "gross_noise", "gross_total", "wealth_fund", "wealth_chart",
        "wealth_noise", "wealth_dealer", "tc_paid")}

    for t in range(T):
        S = np.exp(p[:, t])
        sigma = np.maximum(np.sqrt(var_hat), params.sigma_floor)

        # option book: roll expired straddles into new at-the-money strikes
        age = (t + d.dealer_phase) % params.maturity_days
        tau = (params.maturity_days - age) * dt
        # at t = 0 every dealer opens a book with its own remaining maturity
        roll = (age == 0) | (t == 0)
        sig_d = np.broadcast_to(sigma[:, None], (R, params.n_dealer))
        if params.tc > 0:
            sig_d = leland_volatility(sig_d, params.tc, dt, signs[None, :])
        if roll.any():
            S_b = np.broadcast_to(S[:, None, None], strikes.shape)
            if t > 0:
                payoff = np.abs(S_b - strikes).sum(-1)
                dealer_cash += np.where(roll, position * payoff, 0.0)
            strikes = np.where(roll[..., None], S[:, None, None] * moneyness, strikes)
            premium = straddle_price(S_b, strikes, tau[..., None], sig_d[..., None]).sum(-1)
            dealer_cash -= np.where(roll, position * premium, 0.0)

        S3 = S[:, None, None]
        delta_book = straddle_delta(S3, strikes, tau[..., None], sig_d[..., None]).sum(-1)
        gamma_book = straddle_gamma(S3, strikes, tau[..., None], sig_d[..., None]).sum(-1)

        q_dealer = -position * delta_book - hedge
        q_fund = fund_a * (f[:, t] - p[:, t])[:, None]
        lag = np.maximum(t - d.chart_L, 0)
        momentum = (p[:, t][:, None] - p[rows, lag]) / d.chart_L
        q_chart = chart_c * np.tanh(params.chart_beta * momentum / (sigma[:, None] * np.sqrt(dt)))
        q_noise = params.noise_sd * d.noise[:, t, :]

        net = q_dealer.sum(1) + q_fund.sum(1) + q_chart.sum(1) + q_noise.sum(1)
        p[:, t + 1] = p[:, t] + net / N
        S_new = np.exp(p[:, t + 1])

        # settlement at the new price
        tc = params.tc * np.abs(q_dealer) * S_new[:, None]
        hedge += q_dealer
        dealer_cash -= q_dealer * S_new[:, None] + tc
        for k, q in (("fund", q_fund), ("chart", q_chart), ("noise", q_noise)):
            holdings[k] += q
            cash[k] -= q * S_new[:, None]

        r = p[:, t + 1] - p[:, t]
        var_hat = params.ewma_lambda * var_hat + (1 - params.ewma_lambda) * r**2 / dt

        book_value = straddle_price(S_new[:, None, None], strikes, np.maximum(tau - dt, dt)[..., None],
                                    sig_d[..., None]).sum(-1)
        log["sigma_hat"][:, t] = sigma
        log["net_delta"][:, t] = (position * delta_book + hedge - q_dealer).sum(1)
        # return added by next-day hedging per unit return: -(1/N) sum_j position_j * Gamma_j * S
        log["feedback"][:, t] = -(position * gamma_book).sum(1) * S / N
        log["flow_fund"][:, t] = q_fund.sum(1)
        log["flow_chart"][:, t] = q_chart.sum(1)
        log["flow_noise"][:, t] = q_noise.sum(1)
        log["flow_dealer"][:, t] = q_dealer.sum(1)
        for k, q in (("dealer", q_dealer), ("fund", q_fund), ("chart", q_chart), ("noise", q_noise)):
            log[f"gross_{k}"][:, t] = np.abs(q).sum(1)
        log["gross_total"][:, t] = sum(log[f"gross_{k}"][:, t] for k in ("dealer", "fund", "chart", "noise"))
        for k in ("fund", "chart", "noise"):
            log[f"wealth_{k}"][:, t] = (cash[k] + holdings[k] * S_new[:, None]).sum(1)
        log["wealth_dealer"][:, t] = (dealer_cash + hedge * S_new[:, None] + position * book_value).sum(1)
        log["tc_paid"][:, t] = tc.sum(1)

    return {"log_price": p, "log_fundamental": f, "variance": v, **log}
