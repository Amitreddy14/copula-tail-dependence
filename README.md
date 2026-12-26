# copula-tail-dependence

[![CI](https://github.com/Amitreddy14/copula-tail-dependence/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/copula-tail-dependence/actions/workflows/ci.yml)
[**Live dashboard**](https://amitreddy14.github.io/copula-tail-dependence/)

Correlation says how two stocks move together on average, not whether they crash together. This project
fits a Gaussian and a Student t copula to 12 large US stocks and compares how often each expects both
stocks of a pair to crash on the same day.

## Result

**The Gaussian copula expects far too few joint crashes. The t copula gets much closer, and forecast unseen
days better for all 66 pairs.**

JPMorgan and Bank of America, March 2000 to December 2026. A crash is one of a stock's own worst 1% of days.

| | Joint crashes in 6,725 days | How often |
|---|---:|---|
| What happened | 36 | |
| Gaussian copula, correlation 0.79 | 24.6 | once every 13 months |
| t copula, correlation 0.81, 2.5 degrees of freedom | 39.6 | once every 8 months |

The correlations are almost equal. The gap comes from the tails: the t copula puts tail dependence at 0.58,
and the Gaussian copula always puts it at zero.

### On days the copulas had not seen

All 66 pairs, April 2005 to December 2026. When one stock crashed, how often did the other crash too?

| Data | Crash size | Happened | Gaussian | t |
|---|---|---:|---:|---:|
| Returns as traded | worst 5% | 35% | 21% (p < 0.001) | 30% (p = 0.13) |
| Returns as traded | worst 1% | 33% | 11% (p = 0.002) | 24% (p = 0.20) |
| Volatility removed | worst 5% | 27% | 19% (p < 0.001) | 25% (p = 0.23) |
| Volatility removed | worst 1% | 16% | 10% (p = 0.017) | 18% (p = 0.54) |

A small p-value means the copula's figure is wrong by more than luck explains.

### What the t copula does not fix

- **It did not foresee 2008.** That year the two banks had 27 joint crashes, judged by the five years before.
  The Gaussian copula expected 0.8 and the t copula 1.2. Volatility had risen, and a copula knows nothing
  about that.
- **Part of the tail dependence is volatility.** Bad days bunch up in turbulent months, which makes any two
  stocks crash together. Dividing returns by their expected volatility cuts tail dependence for the two
  banks from 0.58 to 0.49.
- **Crashes are shared more than booms.** With volatility removed, the 66 pairs had 690 joint crashes at the
  1% level but only 373 joint booms. The t copula expects 747 of each, because it is symmetric.

## How it works

1. **Ranks.** Replace each return by its rank among that stock's own returns. This removes each stock's own
   distribution and leaves only how the two are joined.
2. **Fit.** Estimate both copulas by maximum likelihood. The Gaussian has a correlation. The t copula adds
   degrees of freedom: the fewer there are, the more often extreme days are shared.
3. **Joint crash probability.** Integrate each copula over the corner where both ranks are below 1% or 5%.
4. **Tail dependence.** The chance that one stock crashes given that the other does, as crashes get ever
   rarer: `2 · T(−√((ν + 1)(1 − ρ) / (1 + ρ)))`, where `T` is the t distribution with `ν + 1` degrees of
   freedom.

## How the test stays fair

- **No look-ahead.** Copulas and crash thresholds come from the previous 1,260 days and are refitted each
  quarter. A test changes all later returns and checks that no earlier forecast moves.
- **Fixed choices.** Stocks, headline pair, window and crash sizes were set before the first fit.
- **Joined or just volatile?** Every result is shown for returns as traded and with volatility removed.
- **Significance.** p-values come from a block bootstrap that keeps crash clusters and the links between
  pairs. They are not corrected for testing several crash sizes.

## Run it

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```
uv sync
uv run tailcopula fit                  # JPMorgan and Bank of America
uv run tailcopula fit XOM CVX          # any two Yahoo Finance symbols
uv run tailcopula backtest XOM CVX     # test on unseen days
uv run tailcopula build --out site     # dashboard and results.json, about a minute
uv run pytest
```

Prices are cached in `data/`; add `--refresh` to download them again.

| Module | Job |
|---|---|
| `data.py` | Download, validate and cache prices |
| `margins.py` | Ranks, and returns with volatility removed |
| `copulas.py` | Gaussian and t copulas: density, fit, joint probability, tail dependence |
| `crashes.py` | Count what happened, with uncertainty |
| `backtest.py` | Walk-forward forecasts and significance tests |
| `report.py`, `dashboard.html`, `cli.py` | Published results and commands |

## Deployment

GitHub Actions runs linting, type checks and tests on every push. After each US trading day a second
workflow downloads prices, refits everything and publishes the dashboard to GitHub Pages. If a download
fails, the previous page stays online. GitHub pauses scheduled workflows in a public repo after 60 days
without activity; re-enable it from the Actions tab.

## Limits

- All 12 stocks survived to today. Companies that failed in 2008 are missing, so joint crashes are
  understated.
- The Gaussian copula blamed for 2008 modeled when loans default together, not daily stock returns. This
  project tests the same assumption on data that is free.
- Rare crashes are few. At the 1% level one pair has only a few dozen joint crashes in 26 years.
- Yahoo Finance is free but unofficial, and can change or rate-limit without notice.

Educational project, not investment advice.

## References

- Sklar (1959), *Fonctions de répartition à n dimensions et leurs marges*
- Li (2000), *On Default Correlation: A Copula Function Approach*
- Embrechts, McNeil and Straumann (2002), *Correlation and Dependence in Risk Management*
- Demarta and McNeil (2005), *The t Copula and Related Copulas*
