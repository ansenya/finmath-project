"""Per-replication statistics, GARCH(1,1) and bootstrap helpers."""
import numpy as np
from scipy import optimize, signal, stats


def returns_after_burn_in(log_price: np.ndarray, burn_in: int) -> np.ndarray:
    return np.diff(log_price[:, burn_in:], axis=1)


def realised_vol(r: np.ndarray) -> np.ndarray:
    return r.std(axis=-1, ddof=1) * np.sqrt(252)


def excess_kurtosis(r: np.ndarray) -> np.ndarray:
    return stats.kurtosis(r, axis=-1, fisher=True, bias=False)


def acf(x: np.ndarray, lags) -> np.ndarray:
    """Autocorrelation of each row of x at the given lags."""
    x = np.atleast_2d(x)
    x = x - x.mean(axis=-1, keepdims=True)
    denom = (x * x).sum(axis=-1)
    return np.stack([(x[:, l:] * x[:, :-l]).sum(axis=-1) / denom for l in lags], axis=-1)


def extreme_share(r: np.ndarray, k: float = 4.0) -> np.ndarray:
    """Share of days with |r| above k standard deviations of the same run."""
    sd = r.std(axis=-1, ddof=1, keepdims=True)
    return (np.abs(r - r.mean(axis=-1, keepdims=True)) > k * sd).mean(axis=-1)


# Generated with Claude (Anthropic), an AI assistant, when we asked how to fit GARCH(1,1) by QML.
def garch11(r: np.ndarray) -> dict:
    """Gaussian quasi-maximum-likelihood GARCH(1,1) with constant mean.

    sigma2_t = omega + alpha * e_{t-1}^2 + beta * sigma2_{t-1}
    """
    r = np.asarray(r, dtype=float)
    e = r - r.mean()
    var0 = e.var()
    scale = 1.0 / var0  # optimise on unit-variance data for numerical stability
    e2 = e * e * scale

    def nll(theta):
        omega, alpha, beta = theta
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
            return 1e10
        # sigma2_t = omega + alpha e2_{t-1} + beta sigma2_{t-1}, with sigma2_0 = e2_{-1} = 1
        x = omega + alpha * np.concatenate(([1.0], e2[:-1]))
        s2 = signal.lfilter([1.0], [1.0, -beta], x, zi=[beta])[0]
        return 0.5 * np.sum(np.log(s2) + e2 / s2)

    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.85), (0.15, 0.80), (0.03, 0.5)):
        res = optimize.minimize(nll, x0=(1 - a0 - b0, a0, b0), method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta = best.x
    return {"omega": omega / scale, "alpha": alpha, "beta": beta, "persistence": alpha + beta}


def bootstrap_ci(stat, *samples, n_boot: int = 10_000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap. Each sample is resampled independently, by replication."""
    g = np.random.default_rng(seed)
    samples = [np.asarray(s) for s in samples]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        boot[b] = stat(*(s[g.integers(0, s.shape[0], s.shape[0])] for s in samples))
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
