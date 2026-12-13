"""Black-Scholes prices and Greeks, and Leland's transaction-cost volatility."""
import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _d1_d2(S, K, tau, sigma, r=0.0):
    vol_sqrt_t = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def norm_pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def bs_call(S, K, tau, sigma, r=0.0):
    d1, d2 = _d1_d2(S, K, tau, sigma, r)
    return S * ndtr(d1) - K * np.exp(-r * tau) * ndtr(d2)


def bs_put(S, K, tau, sigma, r=0.0):
    d1, d2 = _d1_d2(S, K, tau, sigma, r)
    return K * np.exp(-r * tau) * ndtr(-d2) - S * ndtr(-d1)


def bs_call_delta(S, K, tau, sigma, r=0.0):
    d1, _ = _d1_d2(S, K, tau, sigma, r)
    return ndtr(d1)


def bs_gamma(S, K, tau, sigma, r=0.0):
    d1, _ = _d1_d2(S, K, tau, sigma, r)
    return norm_pdf(d1) / (S * sigma * np.sqrt(tau))


def straddle_price(S, K, tau, sigma, r=0.0):
    return bs_call(S, K, tau, sigma, r) + bs_put(S, K, tau, sigma, r)


def straddle_delta(S, K, tau, sigma, r=0.0):
    # call delta + put delta = 2 N(d1) - 1
    return 2.0 * bs_call_delta(S, K, tau, sigma, r) - 1.0


def straddle_gamma(S, K, tau, sigma, r=0.0):
    return 2.0 * bs_gamma(S, K, tau, sigma, r)


def leland_volatility(sigma, k, dt, position_sign):
    """Leland (1985) adjusted volatility.

    position_sign = -1 for a short option position (writer), +1 for a long one.
    The writer hedges with a higher volatility, the holder with a lower one.
    The holder's variance is floored at 25% of sigma^2: Leland's formula breaks
    down when the Leland number exceeds 1.
    """
    le = np.sqrt(2.0 / np.pi) * k / (sigma * np.sqrt(dt))
    factor = 1.0 - position_sign * le
    return sigma * np.sqrt(np.maximum(factor, 0.25))
