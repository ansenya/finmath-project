"""Statistical tests, stylized facts and every number quoted in the report.

Inputs:  results/metrics.csv, results/main_returns.npz, results/calibration.json, data/processed.csv
Outputs: results/tests.json         all test results
         report/generated/*.tex     tables and \\newcommand macros used by the report and the slides
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abm.metrics import acf, bootstrap_ci, excess_kurtosis, garch11  # noqa: E402
from abm.params import load_baseline  # noqa: E402

ALPHA = 0.05
GEN = ROOT / "report" / "generated"
macros: dict[str, str] = {}


# macro() and fmt_p(): generated with Claude (Anthropic), an AI assistant,
# when we asked how to pass computed numbers into the LaTeX report.
def macro(name: str, value, fmt: str = "{:.3f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value
    return value


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return ">0.999" if p > 0.999 else f"{p:.3f}"


def pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="seed", columns="book", values=col)


def leverage(r: np.ndarray, lags=range(1, 11)) -> np.ndarray:
    """mean over lags of corr(r_t, |r_{t+k}|); negative = leverage effect."""
    r = np.atleast_2d(r)
    out = []
    for l in lags:
        a, b = r[:, :-l], np.abs(r[:, l:])
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        out.append((a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)))
    return np.mean(out, axis=0)


def kurtosis_21d(r: np.ndarray) -> np.ndarray:
    r = np.atleast_2d(r)
    n = r.shape[1] // 21 * 21
    return excess_kurtosis(r[:, :n].reshape(r.shape[0], -1, 21).sum(-1))


def stylized_facts(real: np.ndarray, sim: np.ndarray) -> pd.DataFrame:
    facts = {
        "Annualised volatility": (lambda x: x.std(axis=-1, ddof=1) * np.sqrt(252), True),
        "Lag-1 autocorrelation of $r$": (lambda x: acf(x, [1])[:, 0], True),
        "Mean ACF of $|r|$, lags 1--20": (lambda x: acf(np.abs(x), range(1, 21)).mean(1), True),
        "Mean ACF of $|r|$, lags 21--100": (lambda x: acf(np.abs(x), range(21, 101)).mean(1), True),
        "Excess kurtosis, daily": (excess_kurtosis, True),
        "Excess kurtosis, 21-day returns": (kurtosis_21d, False),
        "Leverage: corr$(r_t, |r_{t+k}|)$, $k=1..10$": (leverage, False),
        "GARCH(1,1) persistence $\\alpha+\\beta$": (lambda x: np.array([garch11(row)["persistence"] for row in np.atleast_2d(x)]), False),
    }
    rows = []
    for name, (f, targeted) in facts.items():
        rv = float(f(real[None])[0])
        sv = f(sim)
        lo, hi = np.quantile(sv, [0.05, 0.95])
        rows.append({"fact": name, "targeted": targeted, "real": rv, "sim_median": float(np.median(sv)),
                     "sim_p05": float(lo), "sim_p95": float(hi), "inside_90": bool(lo <= rv <= hi)})
    return pd.DataFrame(rows)


def test_h1(main: pd.DataFrame, tag: str = "") -> dict:
    rv = pivot(main, "rv")
    d = (rv["short"] - rv["neutral"]).to_numpy()
    w = stats.wilcoxon(d, alternative="greater")
    sw = stats.shapiro(d)
    t = stats.ttest_rel(rv["short"], rv["neutral"], alternative="greater")
    ci = bootstrap_ci(np.mean, d)
    rel = d / rv["neutral"].to_numpy()
    return {
        "n": int(d.size), "mean_rv_short": float(rv["short"].mean()), "mean_rv_neutral": float(rv["neutral"].mean()),
        "mean_diff": float(d.mean()), "ci": ci, "median_diff": float(np.median(d)),
        "rel_mean": float(rel.mean()), "rel_ci": bootstrap_ci(np.mean, rel),
        "cohen_dz": float(d.mean() / d.std(ddof=1)), "dz_ci": bootstrap_ci(lambda x: x.mean() / x.std(ddof=1), d),
        "share_positive": float((d > 0).mean()),
        "W": float(w.statistic), "p": float(w.pvalue),
        "shapiro_W": float(sw.statistic), "shapiro_p": float(sw.pvalue), "skew_d": float(stats.skew(d)),
        "t": float(t.statistic), "t_p": float(t.pvalue),
    }


# Generated with Claude (Anthropic), an AI assistant, when we asked how to compute this effect size.
def rank_biserial(x, y) -> float:
    u = stats.mannwhitneyu(x, y, alternative="greater").statistic
    return 2 * u / (len(x) * len(y)) - 1


def test_h2(main: pd.DataFrame) -> dict:
    k = pivot(main, "kurtosis")
    x, y = k["short"].to_numpy(), k["neutral"].to_numpy()
    mw = stats.mannwhitneyu(x, y, alternative="greater")
    ks = stats.ks_2samp(x, y)
    ex = pivot(main, "extreme_4sd")
    d = x - y  # same seed in both books: the paired test the design allows (added after review, supplementary)
    wp = stats.wilcoxon(d, alternative="greater")
    return {
        "paired_W": float(wp.statistic), "paired_p": float(wp.pvalue), "paired_mean_diff": float(d.mean()),
        "paired_ci": bootstrap_ci(np.mean, d), "paired_sd": float(d.std(ddof=1)),
        "n_short": int(x.size), "n_neutral": int(y.size),
        "median_short": float(np.median(x)), "median_neutral": float(np.median(y)),
        "median_diff": float(np.median(x) - np.median(y)),
        "median_diff_ci": bootstrap_ci(lambda a, b: np.median(a) - np.median(b), x, y),
        "U": float(mw.statistic), "p": float(mw.pvalue),
        "rank_biserial": float(rank_biserial(x, y)), "rb_ci": bootstrap_ci(rank_biserial, x, y, n_boot=4000),
        "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
        "extreme_share_short": float(ex["short"].mean()), "extreme_share_neutral": float(ex["neutral"].mean()),
    }


def test_h3(lel: pd.DataFrame) -> dict:
    s = lel[lel.book == "short"].set_index("seed")
    n = lel[lel.book == "neutral"].set_index("seed")
    df = pd.DataFrame({"k": s["tc"], "A": s["rv"] / n.loc[s.index, "rv"]})
    sp = stats.spearmanr(df["k"], df["A"], alternative="less")

    g = np.random.default_rng(1)
    groups = [grp["A"].to_numpy() for _, grp in df.groupby("k")]
    levels = sorted(df["k"].unique())
    boot = []
    for _ in range(4000):  # resample replications within each level of k
        a = np.concatenate([gr[g.integers(0, gr.size, gr.size)] for gr in groups])
        boot.append(stats.spearmanr(np.repeat(levels, [gr.size for gr in groups]), a).statistic)
    ols = sm.OLS(np.log(df["A"]), sm.add_constant(df["k"])).fit(cov_type="HC3")
    by_level = df.groupby("k")["A"].agg(["mean", "std", "count"]).reset_index()
    return {
        "n": int(len(df)), "rho": float(sp.statistic), "p": float(sp.pvalue),
        "rho_ci": tuple(map(float, np.quantile(boot, [0.025, 0.975]))),
        "ols_slope": float(ols.params["k"]), "ols_ci": tuple(map(float, ols.conf_int().loc["k"])),
        "ols_p": float(ols.pvalues["k"]),
        "by_level": by_level.to_dict(orient="records"),
        "A_mean_k0": float(df.loc[df.k == 0, "A"].mean()), "A_mean_kmax": float(df.loc[df.k == df.k.max(), "A"].mean()),
    }


def exploratory_long(main: pd.DataFrame) -> dict:
    out = {}
    for col in ("rv", "rv_monthly", "ac1"):
        v = pivot(main, col)
        d = (v["long"] - v["neutral"]).to_numpy()
        w = stats.wilcoxon(d)
        out[col] = {"mean_long": float(v["long"].mean()), "mean_neutral": float(v["neutral"].mean()),
                    "mean_short": float(v["short"].mean()),
                    "mean_diff": float(d.mean()), "ci": bootstrap_ci(np.mean, d), "p_two_sided": float(w.pvalue)}
    return out


def sensitivity(sens: pd.DataFrame, by: str = "open_interest") -> pd.DataFrame:
    rows = []
    for oi, grp in sens.groupby(by):
        h = test_h1(grp)
        fb = grp[grp.book == "short"]["feedback_mean"].mean()
        ac1n = grp[grp.book == "neutral"]["ac1"].mean()
        rows.append({by: oi, "feedback": fb, "ac1_neutral": ac1n, **{k: h[k] for k in
                     ("mean_rv_short", "mean_rv_neutral", "mean_diff", "ci", "rel_mean", "rel_ci", "cohen_dz", "p")}})
    return pd.DataFrame(rows)


# mde_paired() and tost(): generated with Claude (Anthropic), an AI assistant,
# when we asked how to compute the detectable effect and an equivalence test.
def mde_paired(d: np.ndarray, power: float = 0.8) -> float:
    """Smallest mean paired difference a one-sided paired t-test at ALPHA detects with the given power."""
    from statsmodels.stats.power import TTestPower
    dz = TTestPower().solve_power(nobs=d.size, alpha=ALPHA, power=power, alternative="larger")
    return float(dz * d.std(ddof=1))


def tost(d: np.ndarray, bound: float) -> float:
    """Equivalence test of mean(d) inside (-bound, bound): the larger of two one-sided t-test p-values."""
    lo = stats.ttest_1samp(d, -bound, alternative="greater").pvalue
    hi = stats.ttest_1samp(d, bound, alternative="less").pvalue
    return float(max(lo, hi))


def robustness(m: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """Exploratory checks added after review: constant fundamental volatility, stronger chartists."""
    cases = [("Baseline", main), ("Constant volatility, $\\xi \\to 0$", m[m.experiment == "const_vol"])]
    ch = m[m.experiment == "chart"]
    cases += [(f"Chartists $\\times {k:g}$", g) for k, g in ch.groupby("chart_mult") if k != 1]
    rows = []
    for name, g in cases:
        g = g[g.book.isin(["short", "neutral"])]
        h = test_h1(g)
        n = g[g.book == "neutral"]
        rows.append({"case": name, "kurtosis": n["kurtosis"].median(), "acf_abs": n["acf_abs_1_20"].mean(),
                     "ac1": n["ac1"].mean(), "chart_share": n["chart_volume_share"].mean(),
                     **{k: h[k] for k in ("rel_mean", "rel_ci", "p")}})
    return pd.DataFrame(rows)


# Generated with Claude (Anthropic), an AI assistant, when we asked how to write the tables as LaTeX.
def write_tables(sf, h1, h2, h3, holm, sens, phi, rob, cal, base):
    GEN.mkdir(parents=True, exist_ok=True)

    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Statistic & Targeted & S\&P 500 & Model, median & Model, 5--95\% \\", r"\midrule"]
    for _, r in sf.iterrows():
        lines.append(f"{r.fact} & {'yes' if r.targeted else 'no'} & ${r.real:.3f}$ & ${r.sim_median:.3f}$ & "
                     f"$[{r.sim_p05:.3f}, {r.sim_p95:.3f}]$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_stylized.tex").write_text("\n".join(lines))

    def ci(c, f="{:.3f}"):
        return f"$[{f.format(c[0])}, {f.format(c[1])}]$"

    lines = [r"\begin{tabular}{llrllccl}", r"\toprule",
             r"Hyp. & Test & $n$ & Statistic & Effect size [95\% CI] & $p$ & $p_{\text{Holm}}$ & Decision \\",
             r"\midrule",
             f"H1 & Wilcoxon & {h1['n']} pairs & $W={h1['W']:.0f}$ & "
             f"$\\Delta RV={h1['mean_diff']:.4f}$ {ci(h1['ci'], '{:.4f}')} & "
             f"{fmt_p(h1['p'])} & {fmt_p(holm[0])} & {'reject $H_0$' if holm[0] < ALPHA else 'keep $H_0$'} \\\\",
             f"H2 & Mann--Whitney & {h2['n_short']}+{h2['n_neutral']} & $U={h2['U']:.0f}$ & "
             f"$r_{{rb}}={h2['rank_biserial']:.2f}$ {ci(h2['rb_ci'], '{:.2f}')} & "
             f"{fmt_p(h2['p'])} & {fmt_p(holm[1])} & {'reject $H_0$' if holm[1] < ALPHA else 'keep $H_0$'} \\\\",
             f"H3 & Spearman & {h3['n']} & $\\rho={h3['rho']:.3f}$ & $\\rho$ {ci(h3['rho_ci'])} & "
             f"{fmt_p(h3['p'])} & {fmt_p(holm[2])} & {'reject $H_0$' if holm[2] < ALPHA else 'keep $H_0$'} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_tests.tex").write_text("\n".join(lines))

    lines = [r"\begin{tabular}{rrcccl}", r"\toprule",
             r"Open interest & Feedback $\bar m$ & $\overline{RV}_{\text{short}}$ & $\overline{RV}_{\text{neutral}}$ & "
             r"Relative effect [95\% CI] & $p$ \\", r"\midrule"]
    for _, r in sens.iterrows():
        mark = r"\textbf{baseline}" if np.isclose(r.open_interest, base.open_interest) else ""
        lines.append(f"{r.open_interest:g} {mark} & {r.feedback:.3f} & {r.mean_rv_short:.4f} & {r.mean_rv_neutral:.4f} & "
                     f"{100 * r.rel_mean:+.2f}\\% [{100 * r.rel_ci[0]:+.2f}, {100 * r.rel_ci[1]:+.2f}] & {fmt_p(r.p)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_sensitivity.tex").write_text("\n".join(lines))

    lines = [r"\begin{tabular}{rrcl}", r"\toprule",
             r"$\varphi$ & Lag-1 autocorr., neutral & Relative effect [95\% CI] & $p$ \\", r"\midrule"]
    for _, r in phi.iterrows():
        mark = r" \textbf{(baseline)}" if abs(r.phi - base.fund_strength * base.n_fund / base.n_agents) < 1e-6 else ""
        lines.append(f"{r.phi:.2f}{mark} & ${r.ac1_neutral:.3f}$ & "
                     f"${100 * r.rel_mean:+.2f}\\%$ $[{100 * r.rel_ci[0]:+.2f}, {100 * r.rel_ci[1]:+.2f}]$ & {fmt_p(r.p)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_phi.tex").write_text("\n".join(lines))

    lines = [r"\begin{tabular}{lccccl}", r"\toprule",
             r"Configuration & Kurtosis & ACF $|r|$ & Lag-1 autocorr. & Chartist volume & Effect of short book [95\% CI] \\",
             r"\midrule"]
    for _, r in rob.iterrows():
        lines.append(f"{r.case} & ${r["kurtosis"]:.2f}$ & ${r.acf_abs:.3f}$ & ${r.ac1:.3f}$ & {100 * r.chart_share:.1f}\\% & "
                     f"${100 * r.rel_mean:+.2f}\\%$ $[{100 * r.rel_ci[0]:+.2f}, {100 * r.rel_ci[1]:+.2f}]$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_robust.tex").write_text("\n".join(lines))

    p = base
    mom = cal["method_of_moments"]
    src_data, src_smm, src_lit, src_ass = "data (MoM)", "data (SMM)", "literature", "assumption"
    prm = [
        ("Agents: fundament. / chartists / noise / dealers", f"{p.n_fund} / {p.n_chart} / {p.n_noise} / {p.n_dealer}", src_ass),
        ("Steps $T$, burn-in, step length", f"{p.T}, {p.burn_in}, 1 trading day", src_ass),
        ("Heston long-run variance $\\theta$", f"{p.theta:.4f}", src_smm),
        ("Heston mean reversion $\\kappa$", f"{p.kappa:.2f}", src_smm),
        ("Heston vol of variance $\\xi$", f"{p.xi:.3f}", src_smm),
        ("Heston correlation $\\rho$", f"{p.rho:.3f}", src_data),
        ("Drift $\\mu$", f"{p.mu:.3f}", src_data),
        ("Fundamentalist strength $a$", f"{p.fund_strength:.3f}", src_smm),
        ("Noise-trader order s.d. $\\sigma_n$", f"{p.noise_sd:.4f}", src_smm),
        ("Chartist strength $c$, gain $\\beta$", f"{p.chart_strength}, {p.chart_beta}", src_ass),
        ("Chartist windows $L_i$ (days)", f"{p.chart_window_min}--{p.chart_window_max}", src_ass),
        ("EWMA decay for $\\hat\\sigma$", f"{p.ewma_lambda}", "literature (RiskMetrics, 1996)"),
        ("Option book per dealer", "straddles, strikes 95/100/105\\%", src_ass),
        ("Option maturity, roll", f"{p.maturity_days} days, staggered", src_ass),
        ("Open interest (straddles per agent)", f"{p.open_interest:g} (5 values in sensitivity)", "assumption, varied"),
        ("Transaction cost $k$ (H3 only)", "0, 0.001, 0.0025, 0.005, 0.01", "literature range, varied"),
    ]
    lines = [r"\begin{tabular}{lll}", r"\toprule", r"Parameter & Baseline value & Source \\", r"\midrule"]
    lines += [f"{a} & {b} & {c} \\\\" for a, b, c in prm]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_params.tex").write_text("\n".join(lines))

    (GEN / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n")


def main():
    base = load_baseline()
    cal = json.loads((ROOT / "results/calibration.json").read_text())
    m = pd.read_csv(ROOT / "results/metrics.csv")
    main_df = m[m.experiment == "main"]
    returns = np.load(ROOT / "results/main_returns.npz")
    real = pd.read_csv(ROOT / "data/processed.csv", index_col=0)["r"].dropna().to_numpy()

    sf = stylized_facts(real, returns["neutral"].astype(float))
    h1 = test_h1(main_df)
    h2 = test_h2(main_df)
    h3 = test_h3(m[m.experiment == "leland"])
    # Holm correction: generated with Claude (Anthropic), an AI assistant.
    reject, holm, _, _ = multipletests([h1["p"], h2["p"], h3["p"]], alpha=ALPHA, method="holm")
    expl = exploratory_long(main_df)
    h3_high = test_h3(m[m.experiment == "leland_high"])
    sens = sensitivity(m[m.experiment == "sensitivity"])
    phi = sensitivity(m[m.experiment == "phi"], by="phi")

    fb = main_df.groupby("book")[["feedback_mean", "dealer_volume_share", "ac1", "rv", "rv_monthly", "kurtosis"]].mean()

    macro("Ndays", cal["data"]["n_days"], "{:d}")
    mom, fit = cal["method_of_moments"], cal["smm"]["fit"]
    macro("CalKappaVix", mom["kappa_vix"], "{:.1f}"); macro("CalXiVix", mom["xi_vix"], "{:.2f}")
    macro("CalThetaRet", mom["theta_returns"], "{:.4f}"); macro("CalThetaVix", mom["theta_vix"], "{:.4f}")
    macro("CalRho", mom["rho"], "{:.2f}"); macro("CalMu", mom["mu"], "{:.3f}")
    macro("CalKappa", base.kappa, "{:.2f}"); macro("CalTheta", base.theta, "{:.4f}"); macro("CalXi", base.xi, "{:.2f}")
    macro("CalFund", base.fund_strength, "{:.2f}"); macro("CalNoise", base.noise_sd, "{:.3f}")
    macro("CalPhi", base.fund_strength * base.n_fund / base.n_agents, "{:.2f}")
    macro("CalNeval", cal["smm"]["n_evaluations"], "{:d}"); macro("CalLoss", fit["loss"], "{:.1f}")
    macro("CalFitRV", fit["rv"]); macro("CalFitACone", fit["ac1"]); macro("CalFitKurt", fit["kurtosis"], "{:.1f}")
    macro("CalFitAcfA", fit["acf_abs_1_20"]); macro("CalFitAcfB", fit["acf_abs_21_100"])
    macro("RealACone", cal["real_moments"]["ac1"]); macro("RealAcfA", cal["real_moments"]["acf_abs_1_20"])
    macro("RealAcfB", cal["real_moments"]["acf_abs_21_100"])
    macro("KurtShareLoss", ((fit["kurtosis"] - cal["real_moments"]["kurtosis"]) / 3.0) ** 2 / fit["loss"] * 100, "{:.0f}")
    macro("DataStart", cal["data"]["start"]); macro("DataEnd", cal["data"]["end"])
    macro("RealRV", cal["real_moments"]["rv"]); macro("RealKurt", cal["real_moments"]["kurtosis"], "{:.1f}")
    macro("FeedbackShort", fb.loc["short", "feedback_mean"]); macro("FeedbackLong", fb.loc["long", "feedback_mean"])
    macro("DealerShare", 100 * fb.loc["neutral", "dealer_volume_share"], "{:.1f}")
    for b in ("short", "neutral", "long"):
        cap = b.capitalize()
        macro(f"RV{cap}", fb.loc[b, "rv"], "{:.4f}"); macro(f"ACone{cap}", fb.loc[b, "ac1"])
        macro(f"RVm{cap}", fb.loc[b, "rv_monthly"], "{:.4f}"); macro(f"Kurt{cap}", fb.loc[b, "kurtosis"], "{:.2f}")
    macro("HoneDiff", h1["mean_diff"], "{:.4f}"); macro("HoneCIlo", h1["ci"][0], "{:.4f}"); macro("HoneCIhi", h1["ci"][1], "{:.4f}")
    macro("HoneRel", 100 * h1["rel_mean"], "{:.2f}"); macro("HoneRelLo", 100 * h1["rel_ci"][0], "{:.2f}")
    macro("HoneRelHi", 100 * h1["rel_ci"][1], "{:.2f}")
    macro("HoneDz", h1["cohen_dz"], "{:.2f}"); macro("HoneW", h1["W"], "{:.0f}"); macro("HoneP", fmt_p(h1["p"]))
    macro("HonePholm", fmt_p(holm[0])); macro("HoneSW", fmt_p(h1["shapiro_p"])); macro("HoneT", h1["t"], "{:.2f}")
    macro("HoneTp", fmt_p(h1["t_p"])); macro("HoneSharePos", 100 * h1["share_positive"], "{:.0f}")
    macro("HoneSkew", h1["skew_d"], "{:.2f}")
    macro("HtwoU", h2["U"], "{:.0f}"); macro("HtwoP", fmt_p(h2["p"])); macro("HtwoPholm", fmt_p(holm[1]))
    macro("HtwoRB", h2["rank_biserial"], "{:.2f}"); macro("HtwoRBlo", h2["rb_ci"][0], "{:.2f}"); macro("HtwoRBhi", h2["rb_ci"][1], "{:.2f}")
    macro("HtwoMedS", h2["median_short"], "{:.2f}"); macro("HtwoMedN", h2["median_neutral"], "{:.2f}")
    macro("HtwoMedDiff", h2["median_diff"], "{:.2f}")
    macro("HtwoMedLo", h2["median_diff_ci"][0], "{:.2f}"); macro("HtwoMedHi", h2["median_diff_ci"][1], "{:.2f}")
    macro("HtwoKSD", h2["ks_D"], "{:.2f}"); macro("HtwoKSp", fmt_p(h2["ks_p"]))
    macro("HtwoExtS", 100 * h2["extreme_share_short"], "{:.2f}"); macro("HtwoExtN", 100 * h2["extreme_share_neutral"], "{:.2f}")
    macro("HthreeRho", h3["rho"]); macro("HthreeRhoLo", h3["rho_ci"][0]); macro("HthreeRhoHi", h3["rho_ci"][1])
    macro("HthreeP", fmt_p(h3["p"])); macro("HthreePholm", fmt_p(holm[2]))
    macro("HthreeSlope", h3["ols_slope"], "{:.2f}"); macro("HthreeSlopeLo", h3["ols_ci"][0], "{:.2f}")
    macro("HthreeSlopeHi", h3["ols_ci"][1], "{:.2f}"); macro("HthreeOLSp", fmt_p(h3["ols_p"]))
    macro("HthreeAzero", h3["A_mean_k0"], "{:.4f}"); macro("HthreeAmax", h3["A_mean_kmax"], "{:.4f}")
    macro("ExplLongRV", expl["rv"]["mean_diff"], "{:.4f}"); macro("ExplLongRVp", fmt_p(expl["rv"]["p_two_sided"]))
    macro("ExplLongRVm", expl["rv_monthly"]["mean_diff"], "{:.4f}"); macro("ExplLongRVmp", fmt_p(expl["rv_monthly"]["p_two_sided"]))
    macro("ExplLongRVmLo", expl["rv_monthly"]["ci"][0], "{:.4f}"); macro("ExplLongRVmHi", expl["rv_monthly"]["ci"][1], "{:.4f}")
    macro("ExplLongRVLo", expl["rv"]["ci"][0], "{:.4f}"); macro("ExplLongRVHi", expl["rv"]["ci"][1], "{:.4f}")
    macro("HthreeHighRho", h3_high["rho"]); macro("HthreeHighRhoLo", h3_high["rho_ci"][0])
    macro("HthreeHighRhoHi", h3_high["rho_ci"][1]); macro("HthreeHighP", fmt_p(h3_high["p"]))
    macro("HthreeHighAzero", h3_high["A_mean_k0"], "{:.4f}"); macro("HthreeHighAmax", h3_high["A_mean_kmax"], "{:.4f}")
    macro("HthreeHighSlope", h3_high["ols_slope"], "{:.2f}")
    macro("HthreeHighSlopeLo", h3_high["ols_ci"][0], "{:.2f}"); macro("HthreeHighSlopeHi", h3_high["ols_ci"][1], "{:.2f}")
    fbl = m[(m.experiment == "leland") & (m.book == "short")].groupby("tc")["feedback_mean"].mean()
    macro("FbLelandZero", fbl.iloc[0]); macro("FbLelandMax", fbl.iloc[-1])
    fbh = m[(m.experiment == "leland_high") & (m.book == "short")].groupby("tc")["feedback_mean"].mean()
    macro("FbHighZero", fbh.iloc[0]); macro("FbHighMax", fbh.iloc[-1])
    macro("ExplLongACone", expl["ac1"]["mean_diff"])
    first_sig = sens[sens.p < ALPHA]["open_interest"]
    macro("SensMinSig", f"{first_sig.min():g}" if len(first_sig) else "none")
    macro("SensNsig", int((sens.p < ALPHA).sum()), "{:d}")
    macro("SensRelMax", 100 * sens["rel_mean"].max(), "{:.1f}")
    macro("SensFbMax", sens["feedback"].max(), "{:.2f}"); macro("SensFbMin", sens["feedback"].min(), "{:.3f}")
    phi_sorted = phi.sort_values("phi")
    macro("PhiMinRel", 100 * phi_sorted.iloc[0]["rel_mean"], "{:+.1f}"); macro("PhiMin", phi_sorted.iloc[0]["phi"], "{:.1f}")
    macro("PhiMaxRel", 100 * phi_sorted.iloc[-1]["rel_mean"], "{:+.1f}"); macro("PhiMax", phi_sorted.iloc[-1]["phi"], "{:.1f}")
    nine = phi_sorted[np.isclose(phi_sorted.phi, 0.9)].iloc[0]
    macro("PhiNineRel", 100 * nine["rel_mean"], "{:+.2f}"); macro("PhiNineACone", nine["ac1_neutral"])
    macro("PhiNineP", fmt_p(nine["p"]))
    macro("PhiNineRelLo", 100 * nine["rel_ci"][0], "{:+.2f}"); macro("PhiNineRelHi", 100 * nine["rel_ci"][1], "{:+.2f}")
    dfr = pd.read_csv(ROOT / "data/processed.csv", index_col=0, parse_dates=True)["r"].dropna()
    ex = dfr[(dfr.index < "2020-02-15") | (dfr.index > "2020-05-31")].to_numpy()
    macro("RealAConeExCovid", float(acf(ex, [1])[0, 0])); macro("RealKurtExCovid", float(excess_kurtosis(ex[None])[0]), "{:.1f}")
    pers = np.array([garch11(row)["persistence"] for row in returns["neutral"].astype(float)])
    macro("GarchBoundShare", 100 * float((pers > 0.999).mean()), "{:.0f}")
    macro("GarchReal", sf.loc[sf.fact.str.startswith("GARCH"), "real"].iloc[0])
    macro("GarchSim", sf.loc[sf.fact.str.startswith("GARCH"), "sim_median"].iloc[0])
    macro("NinsideNinety", int(sf.inside_90.sum()), "{:d}"); macro("Nfacts", len(sf), "{:d}")
    # power and equivalence (added after review; bounds chosen after the results, so exploratory)
    rv = pivot(main_df, "rv")
    d_rel = ((rv["short"] - rv["neutral"]) / rv["neutral"]).to_numpy()
    macro("HoneMDE", 100 * mde_paired(d_rel), "{:.2f}")
    macro("TostBoundRV", 1.0, "{:.0f}"); macro("HoneTostP", fmt_p(tost(d_rel, 0.01)))
    kp = pivot(main_df, "kurtosis")
    d_k = (kp["short"] - kp["neutral"]).to_numpy()
    macro("HtwoMDE", mde_paired(d_k), "{:.2f}")
    macro("HtwoPairedW", h2["paired_W"], "{:.0f}"); macro("HtwoPairedP", fmt_p(h2["paired_p"]))
    macro("HtwoPairedDiff", h2["paired_mean_diff"], "{:.2f}")
    macro("HtwoPairedLo", h2["paired_ci"][0], "{:.2f}"); macro("HtwoPairedHi", h2["paired_ci"][1], "{:.2f}")
    macro("TostBoundKurt", 0.5, "{:.1f}"); macro("HtwoTostP", fmt_p(tost(d_k, 0.5)))
    macro("KurtPfive", np.quantile(kp["neutral"], 0.05), "{:.1f}"); macro("KurtPninetyfive", np.quantile(kp["neutral"], 0.95), "{:.1f}")
    macro("RVsdSeeds", 100 * rv["neutral"].std(ddof=1), "{:.1f}")
    macro("HoneAbsPP", 100 * h1["mean_diff"], "{:.2f}")

    rob = robustness(m, main_df)
    cv = rob[rob.case.str.startswith("Constant")].iloc[0]
    macro("CVKurt", cv["kurtosis"], "{:.2f}"); macro("CVAcf", cv["acf_abs"]); macro("CVRel", 100 * cv["rel_mean"], "{:+.2f}")
    macro("CVRelLo", 100 * cv["rel_ci"][0], "{:+.2f}"); macro("CVRelHi", 100 * cv["rel_ci"][1], "{:+.2f}")
    macro("BaseKurtMed", rob.iloc[0]["kurtosis"], "{:.2f}"); macro("BaseAcf", rob.iloc[0]["acf_abs"])
    ten = rob[rob.case.str.contains("times 10")].iloc[0]
    macro("ChartTenRel", 100 * ten["rel_mean"], "{:+.2f}"); macro("ChartTenShare", 100 * ten["chart_share"], "{:.0f}")
    macro("ChartTenRelLo", 100 * ten["rel_ci"][0], "{:+.2f}"); macro("ChartTenRelHi", 100 * ten["rel_ci"][1], "{:+.2f}")
    macro("ChartTenACone", ten["ac1"])
    nb = main_df[main_df.book == "neutral"]
    for k, name in (("fund", "Fund"), ("chart", "Chart"), ("noise", "Noise"), ("dealer", "Dealer")):
        macro(f"Share{name}", 100 * nb[f"{k}_volume_share"].mean(), "{:.0f}")
    ex_run = np.load(ROOT / "results/example_run.npz")
    fbx = ex_run["short__feedback"][base.burn_in:]
    macro("FbExMean", fbx.mean()); macro("FbExSd", fbx.std(ddof=1))
    macro("FbExLo", np.quantile(fbx, 0.05)); macro("FbExHi", np.quantile(fbx, 0.95))

    macro("Rmain", int(main_df.seed.nunique()), "{:d}")
    macro("Nruns", len(m), "{:d}")

    write_tables(sf, h1, h2, h3, holm, sens, phi, rob, cal, base)
    out = {"alpha": ALPHA, "holm_adjusted": dict(zip(["H1", "H2", "H3"], map(float, holm))),
           "holm_reject": dict(zip(["H1", "H2", "H3"], map(bool, reject))),
           "H1": h1, "H2": h2, "H3": h3, "exploratory_long": expl, "exploratory_H3_high_oi": h3_high,
           "sensitivity": sens.to_dict(orient="records"), "exploratory_phi": phi.to_dict(orient="records"),
           "exploratory_robustness": rob.to_dict(orient="records"), "stylized_facts": sf.to_dict(orient="records")}
    (ROOT / "results/tests.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("holm_adjusted", "holm_reject")}, indent=1))
    print(sf.to_string()); print(sens.to_string())
    print({k: (h1[k] if k in h1 else None) for k in ("mean_diff", "ci", "rel_mean", "cohen_dz", "p", "shapiro_p")})
    print({k: h2[k] for k in ("median_short", "median_neutral", "rank_biserial", "rb_ci", "p", "ks_p")})
    print({k: h3[k] for k in ("rho", "rho_ci", "p", "ols_slope", "ols_ci", "A_mean_k0", "A_mean_kmax")})
    print("H3 high OI:", {k: h3_high[k] for k in ("rho", "rho_ci", "p", "ols_slope", "ols_ci", "A_mean_k0", "A_mean_kmax")})
    print(fbl.to_dict(), fbh.to_dict())
    print(json.dumps(expl, indent=1))
    print(rob.to_string())
    print({k: macros[k] for k in macros if k.startswith(("Hone", "Htwo", "Share", "FbEx", "Tost", "CV", "Chart"))})


if __name__ == "__main__":
    main()
