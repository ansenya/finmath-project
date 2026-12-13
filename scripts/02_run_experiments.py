"""Run every configuration that enters a statistical test.

Experiments (all with the calibrated baseline from results/calibration.json):
  main         short / neutral / long book, seeds 1000-1049      -> H1, H2, exploratory
  sensitivity  open interest x {short, neutral}, seeds 1000-1049 -> sensitivity of H1
  leland       transaction cost k: short at k, neutral at k = 0,
               own seed block per level (2000 + 100 j + i)        -> H3
  leland_high  the same at open interest 0.012, seeds 3000 + 100 j + i
               -> exploratory, added after the H3 result (not pre-registered)
  phi          fundamentalist strength x {short, neutral}, seeds 1000-1049
               -> exploratory, added after the H1 result (not pre-registered)
  const_vol    Heston vol of variance xi -> 0 x {short, neutral}, seeds 1000-1049
               -> exploratory, added after review: where do the stylized facts come from?
  chart        chartist strength x {1, 3, 10} x {short, neutral}, seeds 1000-1049
               -> exploratory, added after review

Outputs:
  results/metrics.csv          one row per run (replication x configuration)
  results/main_returns.npz     daily returns after burn-in, main experiment
  results/example_run.npz      full logs of seed 1000 in the three main configurations
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abm.metrics import acf, excess_kurtosis, extreme_share, realised_vol, returns_after_burn_in  # noqa: E402
from abm.model import draw, simulate  # noqa: E402
from abm.params import load_baseline  # noqa: E402

R = 50
MAIN_SEEDS = np.arange(1000, 1000 + R)
OI_GRID = [0.00075, 0.0015, 0.003, 0.006, 0.012]
TC_GRID = [0.0, 0.001, 0.0025, 0.005, 0.01]
CHART_MULT = [1, 3, 10]
PHI_GRID = [0.3, 0.6, 0.9, 1.3]  # daily share of the mispricing closed by fundamentalists; baseline is calibrated


def run_metrics(params, seeds, draws, **labels) -> tuple[pd.DataFrame, dict]:
    out = simulate(params, seeds, draws)
    b = params.burn_in
    r = returns_after_burn_in(out["log_price"], b)
    if not np.isfinite(r).all():
        raise RuntimeError(f"non-finite returns in {labels}")
    r21 = np.diff(out["log_price"][:, b::21], axis=1)  # non-overlapping 21-day returns
    df = pd.DataFrame({
        **labels,
        "book": params.book, "open_interest": params.open_interest, "tc": params.tc, "seed": seeds,
        "rv": realised_vol(r),
        "rv_monthly": r21.std(axis=1, ddof=1) * np.sqrt(12),
        "kurtosis": excess_kurtosis(r),
        "extreme_4sd": extreme_share(r, 4.0),
        "ac1": acf(r, [1])[:, 0],
        "acf_abs_1_20": acf(np.abs(r), range(1, 21)).mean(axis=1),
        "feedback_mean": out["feedback"][:, b:].mean(axis=1),
        "feedback_abs_mean": np.abs(out["feedback"][:, b:]).mean(axis=1),
        **{f"{k}_volume_share": out[f"gross_{k}"][:, b:].sum(axis=1) / out["gross_total"][:, b:].sum(axis=1)
           for k in ("dealer", "fund", "chart", "noise")},
        "dealer_pnl": out["wealth_dealer"][:, -1] - out["wealth_dealer"][:, b],
        "tc_paid": out["tc_paid"][:, b:].sum(axis=1),
        "max_drawdown": max_drawdown(out["log_price"][:, b:]),
    })
    return df, out


def max_drawdown(logp: np.ndarray) -> np.ndarray:
    return 1 - np.exp((logp - np.maximum.accumulate(logp, axis=1)).min(axis=1))


def main():
    base = load_baseline()
    rows, t0 = [], time.time()

    draws_main = draw(base, MAIN_SEEDS)
    main_returns, example = {}, {}
    for book in ("short", "neutral", "long"):
        df, out = run_metrics(base.with_(book=book), MAIN_SEEDS, draws_main, experiment="main")
        rows.append(df)
        main_returns[book] = returns_after_burn_in(out["log_price"], base.burn_in).astype(np.float32)
        example.update({f"{book}__{k}": v[0] for k, v in out.items()})
    np.savez_compressed(ROOT / "results/main_returns.npz", **main_returns)
    np.savez_compressed(ROOT / "results/example_run.npz", **example)
    print(f"main done {time.time() - t0:.0f}s", flush=True)

    for oi in OI_GRID:
        for book in ("short", "neutral"):
            df, _ = run_metrics(base.with_(book=book, open_interest=oi), MAIN_SEEDS, draws_main,
                                experiment="sensitivity")
            rows.append(df)
    print(f"sensitivity done {time.time() - t0:.0f}s", flush=True)

    for j, k in enumerate(TC_GRID):
        seeds = 2000 + 100 * j + np.arange(R)
        d = draw(base, seeds)
        rows.append(run_metrics(base.with_(book="short", tc=k), seeds, d, experiment="leland")[0])
        rows.append(run_metrics(base.with_(book="neutral", tc=0.0), seeds, d, experiment="leland",
                                level_tc=k)[0])
    print(f"leland done {time.time() - t0:.0f}s", flush=True)

    high = base.with_(open_interest=OI_GRID[-1])
    for j, k in enumerate(TC_GRID):
        seeds = 3000 + 100 * j + np.arange(R)
        d = draw(base, seeds)
        rows.append(run_metrics(high.with_(book="short", tc=k), seeds, d, experiment="leland_high")[0])
        rows.append(run_metrics(high.with_(book="neutral", tc=0.0), seeds, d, experiment="leland_high",
                                level_tc=k)[0])
    print(f"leland_high done {time.time() - t0:.0f}s", flush=True)

    share = base.n_fund / base.n_agents
    for phi in PHI_GRID + [base.fund_strength * share]:
        for book in ("short", "neutral"):
            df, _ = run_metrics(base.with_(book=book, fund_strength=phi / share), MAIN_SEEDS, draws_main,
                                experiment="phi")
            df["phi"] = phi
            rows.append(df)
    print(f"phi done {time.time() - t0:.0f}s", flush=True)

    for book in ("short", "neutral"):
        rows.append(run_metrics(base.with_(book=book, xi=1e-6), MAIN_SEEDS, draws_main, experiment="const_vol")[0])
    print(f"const_vol done {time.time() - t0:.0f}s", flush=True)

    for mult in CHART_MULT:
        for book in ("short", "neutral"):
            df, _ = run_metrics(base.with_(book=book, chart_strength=mult * base.chart_strength), MAIN_SEEDS,
                                draws_main, experiment="chart")
            df["chart_mult"] = mult
            rows.append(df)
    print(f"chart done {time.time() - t0:.0f}s", flush=True)

    metrics = pd.concat(rows, ignore_index=True)
    metrics["level_tc"] = metrics["level_tc"].fillna(metrics["tc"]) if "level_tc" in metrics else metrics["tc"]
    metrics.to_csv(ROOT / "results/metrics.csv", index=False)
    print(metrics.groupby(["experiment", "book", "open_interest", "level_tc"])[["rv", "kurtosis", "feedback_mean"]].mean())


if __name__ == "__main__":
    main()
