"""All figures of the report and the slides -> figures/*.pdf

Inputs: results/metrics.csv, results/main_returns.npz, results/example_run.npz,
        results/tests.json, data/processed.csv
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abm.metrics import acf  # noqa: E402
from abm.params import load_baseline  # noqa: E402

FIG = ROOT / "figures"
COL = {"short": "#f47230", "neutral": "#257de0", "long": "#00b894", "real": "#191919", "muted": "#9c9c9c"}
LABEL = {"short": "Short gamma", "neutral": "Neutral", "long": "Long gamma"}

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6, "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555", "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def fig_stylized(real, sim):
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.4))
    lim = 1.05 * np.abs(real).max()
    ax[0, 0].plot(real, color=COL["real"], lw=0.5)
    ax[0, 0].set(title="(a) S&P 500, daily log returns", ylim=(-lim, lim), xlabel="Trading day")
    ax[0, 1].plot(sim[0], color=COL["neutral"], lw=0.5)
    ax[0, 1].set(title="(b) Model, neutral baseline, one replication", ylim=(-lim, lim), xlabel="Trading day after burn-in")

    lags = np.arange(1, 101)
    a_real = acf(np.abs(real), lags)[0]
    a_sim = acf(np.abs(sim), lags)
    lo, med, hi = np.quantile(a_sim, [0.05, 0.5, 0.95], axis=0)
    ax[1, 0].fill_between(lags, lo, hi, color=COL["neutral"], alpha=0.18, lw=0, label="Model, 5–95%")
    ax[1, 0].plot(lags, med, color=COL["neutral"], label="Model, median")
    ax[1, 0].plot(lags, a_real, color=COL["real"], lw=1.0, label="S&P 500")
    ax[1, 0].plot(lags, acf(real, lags)[0], color=COL["muted"], lw=0.8, ls="--", label="S&P 500, raw returns")
    ax[1, 0].axhline(0, color="#999999", lw=0.6)
    ax[1, 0].set(title="(c) Autocorrelation of |returns|", xlabel="Lag (days)")
    ax[1, 0].legend(loc="upper right", fontsize=7, handlelength=1.5)

    z_real = (real - real.mean()) / real.std()
    z_sim = ((sim - sim.mean(1, keepdims=True)) / sim.std(1, keepdims=True)).ravel()
    bins = np.linspace(-8, 8, 81)
    for z, c, lab in ((z_sim, COL["neutral"], "Model (all replications)"), (z_real, COL["real"], "S&P 500")):
        h, e = np.histogram(z, bins=bins, density=True)
        mid = (e[1:] + e[:-1]) / 2
        ax[1, 1].semilogy(mid[h > 0], h[h > 0], color=c, lw=1.0 if c == COL["real"] else 1.4, label=lab)
    x = np.linspace(-8, 8, 400)
    ax[1, 1].semilogy(x, stats.norm.pdf(x), color=COL["muted"], ls="--", lw=0.9, label="Normal")
    ax[1, 1].set(title="(d) Density of standardised returns", xlabel="Return / s.d.", ylim=(1e-5, 3))
    ax[1, 1].legend(loc="lower center", fontsize=7, handlelength=1.5)
    fig.tight_layout()
    save(fig, "fig_stylized")


def fig_mechanism(ex, main, base):
    b, w = base.burn_in, 400
    t = np.arange(w)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    for book in ("short", "long"):
        y = ex[f"{book}__feedback"][b:b + w]
        ax[0].plot(t, y, color=COL[book], lw=0.9)
        ax[0].text(w * 0.62, 0.21 if book == "short" else -0.215, LABEL[book], fontsize=8, color="#333333")
    ax[0].axhline(0, color="#999999", lw=0.6)
    ax[0].set(ylabel="Feedback $m_t$", xlabel="Trading day after burn-in",
              title="(a) Feedback $m_t$, seed 1000, baseline book")

    ac = main.pivot(index="seed", columns="book", values="ac1")
    g = np.random.default_rng(0)
    for i, book in enumerate(("short", "neutral", "long")):
        y = ac[book].to_numpy()
        ax[1].scatter(i + g.uniform(-0.13, 0.13, y.size), y, s=9, color=COL[book], alpha=0.6, lw=0)
        ax[1].hlines(y.mean(), i - 0.27, i + 0.27, color="#191919", lw=1.4)
        ax[1].text(i, y.max() + 0.02, f"{y.mean():.2f}", ha="center", fontsize=8)
    ax[1].set_ylim(top=ac.to_numpy().max() + 0.09)
    ax[1].set(xticks=[0, 1, 2], xticklabels=["Short", "Neutral", "Long"], ylabel="Lag-1 autocorrelation",
              title="(b) Lag-1 autocorrelation of returns")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_mechanism")


def fig_h1(main, tests):
    rv = main.pivot(index="seed", columns="book", values="rv")
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    g = np.random.default_rng(0)
    rows = (("short", "Short − neutral\n(H1, pre-registered)"), ("long", "Long − neutral\n(exploratory)"))
    for i, (book, lab) in enumerate(rows):
        y = 100 * (rv[book] / rv["neutral"] - 1).to_numpy()
        ax.scatter(i + g.uniform(-0.13, 0.13, y.size), y, s=10, color=COL[book], alpha=0.6, lw=0)
        se = y.std(ddof=1) / np.sqrt(y.size)
        ax.errorbar(i + 0.3, y.mean(), yerr=1.96 * se, color="#191919", capsize=3, lw=1.2, marker="o", ms=4)
        ax.text(i + 0.38, y.mean(), f"{y.mean():+.2f}%", va="center", fontsize=8)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set(xticks=[0, 1], xticklabels=[r[1] for r in rows], xlim=(-0.5, 1.8),
           ylabel="Change in RV vs neutral, % (same seed)", title="Daily realised volatility, baseline book, 50 seeds")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_h1")


def fig_h2(main, tests):
    k = main.pivot(index="seed", columns="book", values="kurtosis")
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for book in ("neutral", "short"):
        x = np.sort(k[book].to_numpy())
        ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=COL[book], label=LABEL[book])
    h2 = tests["H2"]
    ax.text(0.98, 0.05, f"$r_{{rb}}$ = {h2['rank_biserial']:.2f}\n$p_{{Holm}}$ = {tests['holm_adjusted']['H2']:.3g}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.set(xlabel="Excess kurtosis of daily returns", ylabel="Share of replications ≤ x", title="Kurtosis, H2 (ECDF)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_h2")


def fig_h3(m, tests):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    panels = (("leland", tests["H3"], f"$p_{{Holm}}$ = {tests['holm_adjusted']['H3']:.3g}",
               "(a) H3, baseline book (pre-registered)"),
              ("leland_high", tests["exploratory_H3_high_oi"], f"p = {tests['exploratory_H3_high_oi']['p']:.2g} (no Holm)",
               "(b) Large book, OI = 0.012 (exploratory)"))
    g = np.random.default_rng(0)
    for ax, (exp, res, ptxt, title) in zip(axes, panels):
        lel = m[m.experiment == exp]
        s_ = lel[lel.book == "short"].set_index("seed")
        n_ = lel[lel.book == "neutral"].set_index("seed")
        A = s_["rv"] / n_.loc[s_.index, "rv"]
        k = s_["tc"]
        levels = sorted(k.unique())
        for i, lv in enumerate(levels):
            a = A[k == lv].to_numpy()
            ax.scatter(i + g.uniform(-0.15, 0.15, a.size), a, s=8, color=COL["short"], alpha=0.45, lw=0)
            se = a.std(ddof=1) / np.sqrt(a.size)
            ax.errorbar(i, a.mean(), yerr=1.96 * se, color="#191919", capsize=3, lw=1.2, marker="o", ms=4)
        ax.axhline(1, color="#999999", lw=0.6)
        ax.set(xticks=range(len(levels)), xticklabels=[f"{lv:g}" for lv in levels], xlabel="Transaction cost k", title=title)
        ax.text(0.98, 0.95, f"Spearman ρ = {res['rho']:.3f}\n{ptxt}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    axes[0].set_ylabel("A = RV short / RV neutral")
    fig.tight_layout()
    save(fig, "fig_h3")


def fig_sensitivity(tests, base):
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    panels = ((pd.DataFrame(tests["sensitivity"]), "open_interest", True,
               "(a) Book size (pre-registered)", "Open interest, log scale", base.open_interest),
              (pd.DataFrame(tests["exploratory_phi"]), "phi", False,
               "(b) Fundamentalist strength φ (exploratory)", "φ: share of mispricing closed per day",
               base.fund_strength * base.n_fund / base.n_agents))
    for a, (df, col, logx, title, xlabel, bline) in zip(ax, panels):
        df = df.sort_values(col)
        x = df[col].to_numpy()
        y = 100 * df["rel_mean"].to_numpy()
        lo = y - 100 * np.array([c[0] for c in df["rel_ci"]])
        hi = 100 * np.array([c[1] for c in df["rel_ci"]]) - y
        a.errorbar(x, y, yerr=[lo, hi], color=COL["short"], marker="o", ms=5, capsize=3, lw=1.4)
        lab = df["feedback"] if col == "open_interest" else df["ac1_neutral"]
        pre = "m" if col == "open_interest" else "ac1"
        for i, (xi, yi, v) in enumerate(zip(x, y, lab)):
            off = (-46, 2) if i == len(x) - 1 else (5, -11)
            a.annotate(f"{pre} = {v:.2f}", (xi, yi), textcoords="offset points", xytext=off, fontsize=7, color="#555555")
        a.axhline(0, color="#999999", lw=0.6)
        a.axvline(bline, color="#bbbbbb", lw=0.8, ls=":")
        if logx:
            a.set_xscale("log")
            a.set_xticks(x, [f"{v:g}" for v in x])
            a.minorticks_off()
        a.set(title=title, xlabel=xlabel)
    ax[0].set_ylabel("RV short vs neutral, %")
    fig.tight_layout()
    save(fig, "fig_sensitivity")


def main():
    FIG.mkdir(exist_ok=True)
    base = load_baseline()
    m = pd.read_csv(ROOT / "results/metrics.csv")
    tests = json.loads((ROOT / "results/tests.json").read_text())
    ret = np.load(ROOT / "results/main_returns.npz")
    ex = np.load(ROOT / "results/example_run.npz")
    real = pd.read_csv(ROOT / "data/processed.csv", index_col=0)["r"].dropna().to_numpy()
    main_df = m[m.experiment == "main"]
    fig_stylized(real, ret["neutral"].astype(float))
    fig_mechanism(ex, main_df, base)
    fig_h1(main_df, tests)
    fig_h2(main_df, tests)
    fig_h3(m, tests)
    fig_sensitivity(tests, base)
    print(sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
