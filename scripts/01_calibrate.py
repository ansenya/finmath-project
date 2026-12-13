"""Calibrate the baseline to S&P 500 and VIX (FRED, 2017-01-01 .. 2025-12-31).

1. Method of moments on the data: rho = corr(returns, VIX^2 innovations), mu from
   mean returns; kappa, theta, xi from an AR(1) of VIX^2 are the starting point.
2. Simulated method of moments (Nelder-Mead, common random numbers): theta, kappa,
   xi, fundamentalist strength and noise-trader scale are chosen so that the
   neutral baseline matches five moments of real daily returns: annualised
   volatility, lag-1 autocorrelation, mean ACF of |r| at lags 1-20 and 21-100,
   excess kurtosis.
Untargeted stylized facts (leverage effect, aggregational Gaussianity, GARCH
persistence) are checked afterwards in 03_analysis.py.

Output: results/calibration.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abm.metrics import acf, excess_kurtosis, garch11, realised_vol, returns_after_burn_in  # noqa: E402
from abm.model import simulate  # noqa: E402
from abm.params import Params  # noqa: E402

START, END = "2017-01-01", "2025-12-31"
CALIBRATION_SEEDS = range(9000, 9020)  # disjoint from every experiment seed


def load_data() -> pd.DataFrame:
    spx = pd.read_csv(ROOT / "data/raw/SP500.csv", parse_dates=["observation_date"], na_values=".")
    vix = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"], na_values=".")
    df = spx.merge(vix, on="observation_date").set_index("observation_date").loc[START:END].dropna()
    df["r"] = np.log(df["SP500"]).diff()
    df["v"] = (df["VIXCLS"] / 100) ** 2
    df.to_csv(ROOT / "data/processed.csv")
    return df.dropna()


MOMENT_SCALES = {"rv": 0.01, "ac1": 0.02, "acf_abs_1_20": 0.02, "acf_abs_21_100": 0.02, "kurtosis": 3.0}
SMM_PARAMS = ("theta", "kappa", "xi", "fund_strength", "noise_sd")


def moments(r: np.ndarray) -> dict:
    """Average over replications (rows) of the calibration moments."""
    r = np.atleast_2d(r)
    return {
        "rv": float(realised_vol(r).mean()),
        "ac1": float(acf(r, [1]).mean()),
        "acf_abs_1_20": float(acf(np.abs(r), range(1, 21)).mean()),
        "acf_abs_21_100": float(acf(np.abs(r), range(21, 101)).mean()),
        "kurtosis": float(excess_kurtosis(r).mean()),
    }


def estimate_heston_mom(df: pd.DataFrame, dt: float) -> dict:
    v, r = df["v"].to_numpy(), df["r"].to_numpy()
    x, y = v[:-1], v[1:]
    b, a = np.polyfit(x, y, 1)
    e = y - (a + b * x)
    theta_p = r.var(ddof=1) / dt
    return {
        "kappa_vix": (1 - b) / dt,
        "theta_vix": a / (1 - b),
        "xi_vix": float(np.sqrt(np.mean(e**2 / (x * dt)))),
        "rho": float(np.corrcoef(r[1:], e)[0, 1]),
        "theta_returns": theta_p,
        "mu": r.mean() / dt + 0.5 * theta_p,
    }


def loss(sim: dict, real: dict) -> float:
    return sum(((sim[k] - real[k]) / s) ** 2 for k, s in MOMENT_SCALES.items())


def main():
    base = Params()
    df = load_data()
    r = df["r"].to_numpy()
    real = moments(r)
    mom = estimate_heston_mom(df, base.dt)
    print("real:", real, "\nmethod of moments:", mom)

    p0 = base.with_(book="neutral", rho=float(mom["rho"]), mu=float(mom["mu"]))
    x0 = np.log([mom["theta_returns"], mom["kappa_vix"], mom["xi_vix"], 3.0, 0.15])
    history = []

    def objective(x):
        kw = dict(zip(SMM_PARAMS, map(float, np.exp(x))))
        out = simulate(p0.with_(**kw), CALIBRATION_SEEDS)
        m = moments(returns_after_burn_in(out["log_price"], p0.burn_in))
        val = loss(m, real) if np.isfinite(list(m.values())).all() else 1e6
        history.append({**kw, **m, "loss": val})
        return val

    res = optimize.minimize(objective, x0, method="Nelder-Mead",
                            options={"maxfev": 220, "xatol": 1e-3, "fatol": 1e-3})
    hist = pd.DataFrame(history).sort_values("loss").reset_index(drop=True)
    hist.to_csv(ROOT / "results/calibration_smm_path.csv", index=False)
    best = hist.iloc[0]
    print(hist.head(5).to_string())

    params = {k: float(best[k]) for k in SMM_PARAMS}
    params.update(rho=float(mom["rho"]), mu=float(mom["mu"]))
    result = {
        "data": {"source": "FRED (series SP500 and VIXCLS)", "start": str(df.index[0].date()),
                 "end": str(df.index[-1].date()), "n_days": int(len(df))},
        "real_moments": real,
        "real_garch": garch11(r),
        "method_of_moments": mom,
        "smm": {"targets": list(MOMENT_SCALES), "scales": MOMENT_SCALES, "seeds": [min(CALIBRATION_SEEDS), max(CALIBRATION_SEEDS)],
                "n_evaluations": len(history), "converged": bool(res.success),
                "fit": {k: float(best[k]) for k in list(MOMENT_SCALES) + ["loss"]}},
        "params": params,
    }
    (ROOT / "results/calibration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
