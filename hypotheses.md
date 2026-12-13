# Pre-registered hypotheses

Written and committed before the first experimental run. The git history is the record: this commit comes before any file in `results/`. If the analysis leads to new questions, they are reported as exploratory, and this file is not edited.

## Research question
Does delta hedging by option dealers stabilise or destabilise the underlying market, and does the sign of the dealers' net gamma decide which?

When customers buy options, dealers are short gamma. A short-gamma dealer who stays delta-neutral must buy after the price rises and sell after it falls, so hedging pushes the price further in the direction it already moved. A long-gamma dealer does the opposite. Theory predicts that this feedback raises volatility in the first case (Frey & Stremme, 1997; Platen & Schweizer, 1998; Sircar & Papanicolaou, 1998). Empirical work links dealer gamma positioning to stock return dynamics (Ni et al., 2021; Baltussen et al., 2021; Barbon & Buraschi, 2021).

## Design common to all hypotheses
- Three configurations of the dealers' option book: **short** (every dealer is short the book), **neutral** (half of the dealers are short and half are long, so net gamma is about zero), **long** (every dealer is long). Everything else is identical. In every configuration the dealers trade.
- One observation = one replication (one random seed). Statistics are never computed across the time steps of one run.
- 50 replications per configuration, T = 1500 daily steps, the first 250 steps are discarded as burn-in.
- Common random numbers: replication *i* uses the same seed in every configuration, so H1 comparisons are paired. Replications are independent of each other.
- Significance level α = 0.05 for each test. The three hypotheses are tested on output of the same model, so their p-values are corrected by the **Holm** procedure.
- Every test is reported with an effect size and a 95% confidence interval (percentile bootstrap over replications, 10,000 resamples).

## H1 (principal): short-gamma hedging raises volatility
- **Quantity:** annualised realised volatility of the simulated price, RV = sd(daily log returns after burn-in) × √252, one value per replication.
- **Prediction and reason:** RV_short > RV_neutral. Hedging flow of a short-gamma dealer is positive feedback on returns (Frey & Stremme, 1997; Platen & Schweizer, 1998).
- **H0:** the median of the paired differences D_i = RV_short,i − RV_neutral,i is 0. **H1:** the median is > 0.
- **Test:** one-sided Wilcoxon signed-rank test on D_i (paired by seed), α = 0.05, Holm-corrected. Effect size: mean of D_i with a bootstrap 95% CI, and Cohen's d_z. Assumption check: symmetry of D_i (Wilcoxon). If Shapiro–Wilk does not reject normality of D_i, a paired t-test is reported as a robustness check.
- **Sensitivity analysis:** the size of the dealers' option book (open interest) is varied over 5 values, and H1 is re-estimated at each value.

## H2 (auxiliary): short-gamma hedging fattens the tails
- **Quantity:** excess kurtosis of daily log returns after burn-in, one value per replication.
- **Prediction and reason:** kurtosis_short > kurtosis_neutral. Dealer gamma is concentrated near strikes and near expiry, so the feedback is strong at some times and weak at others. This time-varying amplification should produce occasional large moves (Barbon & Buraschi, 2021; Baltussen et al., 2021).
- **H0:** excess kurtosis has the same distribution in both configurations. **H1:** it is stochastically larger under short gamma.
- **Test:** one-sided Mann–Whitney U test, α = 0.05, Holm-corrected. It does not assume normality and ignores the pairing, which makes it conservative. Effect size: rank-biserial correlation with a bootstrap 95% CI, and the difference of medians with a bootstrap 95% CI. Supplement: two-sample Kolmogorov–Smirnov test on the same samples.

## H3 (auxiliary): Leland transaction costs weaken the amplification
- **Setting:** dealers pay proportional transaction cost k on every trade in the underlying. Following Leland (1985), they price and hedge with the adjusted volatility σ_L² = σ² (1 + √(2/π) · k / (σ √Δt)), where Δt is the hedging interval. A larger σ_L makes the book's gamma flatter near the money, so a given price move triggers less hedging.
- **Quantity:** amplification ratio A = RV_short(k) / RV_neutral(k = 0), computed for the same seed.
- **Prediction and reason:** A decreases as k grows. The feedback is proportional to the hedger's gamma (Frey & Stremme, 1997), and the Leland adjustment lowers gamma at the money (Leland, 1985).
- **Levels:** k ∈ {0, 0.001, 0.0025, 0.005, 0.01}, 50 replications per level. Each level uses its own block of seeds, so the 250 observations are independent.
- **H0:** Spearman correlation between k and A is 0. **H1:** it is < 0.
- **Test:** one-sided Spearman rank correlation, α = 0.05, Holm-corrected. Effect size: ρ with a bootstrap 95% CI. Supplement: OLS regression log A = a + b·k with heteroskedasticity-robust (HC3) standard errors and a 95% CI for b.

## Exploratory (not part of the Holm family)
- Long vs neutral: is volatility lower under long gamma?
- Calibration check: GARCH(1,1) persistence α+β on real and simulated returns.
