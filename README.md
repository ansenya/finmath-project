# Does option dealers' hedging destabilise the market?

Financial Mathematics project (final exam), HSE FCS. Authors: Arseniy Anoshin and Boris Kechko.

This is an agent-based market with fundamentalists, chartists, noise traders and option dealers. The dealers hedge straddle books with Black–Scholes deltas, and the fundamental value follows Heston. The model is calibrated to the S&P 500 and the VIX (FRED, 2017–2025). We test whether short-gamma hedging raises volatility (H1), fattens the tails (H2), and whether Leland transaction costs weaken the effect (H3). The hypotheses are in [`hypotheses.md`](hypotheses.md) and were committed before the first experimental run.

**Main result.** At the calibrated baseline, the effect of short-gamma hedging on daily volatility is practically zero (−0.65%, inside ±1% by an exploratory equivalence test): the calibrated market overshoots from day to day, and the dealers' positive feedback offsets part of that. Volatility rises when the option book is about four times larger, or, in an exploratory check, when the market under-reacts instead of overshooting. None of H1–H3 survives the Holm correction at the baseline. Exploratory analyses (Leland costs with a large book, the strength of the fundamentalists) are marked as such in the report.

## Deliverables
- Report: [`report/report.pdf`](report/report.pdf)
- Slides: submitted separately, not kept in the repository
- Statement of contributions: [`contributions/contributions.pdf`](contributions/contributions.pdf)

## Reproduce
Python 3.14. All seeds are fixed. The whole pipeline takes about two minutes on a laptop.
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/01_calibrate.py        # -> results/calibration.json
.venv/bin/python scripts/02_run_experiments.py  # -> results/metrics.csv, results/*.npz
.venv/bin/python scripts/03_analysis.py         # -> results/tests.json, report/generated/*.tex
.venv/bin/python scripts/04_figures.py          # -> figures/*.pdf
cd report && latexmk -pdf report.tex
```
Every number in the report comes from `report/generated/numbers.tex`, which `03_analysis.py` writes.

## Use of generative AI tools
We chose the topic in a discussion with a generative AI assistant. Some of the harder code was generated with Claude (Anthropic) when we asked how to implement a particular step; each such place is marked by a comment in the code. The unit tests were written with an AI assistant, and an AI assistant checked the report and its references. The full list is in the appendix "Use of generative AI tools" of the report.

## Layout
| Path | Content |
|---|---|
| `src/abm/model.py` | agents, linear-impact matching, option books, dealer hedging, logging |
| `src/abm/options.py` | Black–Scholes prices and Greeks, Leland volatility |
| `src/abm/params.py` | parameters; calibrated values are loaded from `results/calibration.json` |
| `src/abm/metrics.py` | realised volatility, kurtosis, ACF, GARCH(1,1), bootstrap |
| `scripts/` | the four pipeline steps above |
| `data/raw/` | FRED series `SP500` and `VIXCLS` |
| `results/` | calibration, per-run metrics, test results |
| `tests/` | unit tests |

## Seeds
- Calibration: 9000–9019.
- Main experiment, sensitivity analysis and the exploratory checks (φ, constant volatility, chartist strength): 1000–1049.
- H3: 2000 + 100·j + i.
- Exploratory H3 with the large book: 3000 + 100·j + i.
