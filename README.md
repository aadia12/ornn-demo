# Hedging GPU compute costs with the OCPI

**An interactive dashboard that measures how much of a GPU buyer's budget risk a hedge on the Ornn Compute Price Index (OCPI) can remove, and what that depends on.**

**Try it: [ocpi-hedging-dashboard-aadi.streamlit.app](https://ocpi-hedging-dashboard-aadi.streamlit.app/)**

![The dashboard: scenario, headline metrics, cost distribution with and without the hedge, and simulated index paths](docs/images/dashboard.png)

## The question

An AI startup needs 500 H100 GPUs for the next 12 months. It pays its own provider's price, which moves with the market. How much budget risk does it carry, and how much of it can a hedge settled on the OCPI, a transaction-based benchmark for GPU rental prices, take away?

At the December 7, 2026 index of $2.96 per GPU-hour, that's a $12.96M budget. With the buyer's price 0.8 correlated with the index, the optimal hedge removes **64% of the budget variance** (95% CI 61–64%).

## Findings

- **Basis risk sets the ceiling.** At the optimal hedge ratio, the share of variance removed equals ρ², the square of the correlation between the buyer's price and the index. The simulation reproduces this closed form, which is how the model is checked. Because a buyer pays a regional, provider-specific price rather than the global index, regional sub-indices would make a hedge much more effective.
- **A naive full hedge can add risk.** Hedging 100% of usage increases budget variance when ρ is below about 0.5. The optimal ratio, h* = ρ · σ_buyer / σ_index, avoids this.
- **Daily volatility overstates the risk a budget faces.** OCPI's daily moves partly reverse within a week (a variance ratio well below 1), so volatility from daily returns runs far above volatility from weekly returns. The model calibrates from weekly returns.
- **A hedge is insurance, not a bet.** A backtest on realized OCPI history shows the hedge saving money on some GPUs and losing on others. What decides it is the average index over the period versus the locked price, not where prices finished.

## What the dashboard shows

- **Headline metrics:** variance removed in simulation and in theory, the hedge ratio, and the number of simulated futures.
- **Total cost across simulated futures:** the distribution of the year's bill with and without the hedge.
- **Simulated index paths:** a fan chart of the middle 50% and 90% of paths.
- **Bad case:** the 95th-percentile cost, hedged and unhedged, with a confidence interval from the volatility estimate.
- **Variance removed vs. correlation:** how hedge effectiveness falls as basis risk grows.
- **Backtest:** what locking a swap at the start of the recorded history would have done.

Every input is a control: GPU, number of GPUs, contract length, correlation, volatilities, hedge ratio and simulation count.

## How it works

- **Data.** Daily settled OCPI values for each GPU on Ornn's free public API, seven as of December 2026. The free tier only serves a rolling three-month window, so a GitHub Action pulls the index every weekday and merges it into `data/ocpi_history.csv`. The history now runs from June 20, 2026 and keeps growing. Each pull runs data-quality checks, and the merge never overwrites stored history.
- **Simulation.** A Monte Carlo of 10,000 monthly price paths over the contract. The index follows a log random walk with volatility calibrated from weekly OCPI returns and no assumed drift. The buyer's price takes ρ times the index's shock plus independent noise.
- **Hedge.** A strip of monthly swaps locked at today's index. When the index settles above the locked price the hedge pays the buyer the difference, and when it settles below the buyer pays.
- **Uncertainty.** Confidence intervals come from a stationary block bootstrap of daily returns. It resamples blocks rather than single days, because daily returns aren't independent.

## Limitations

- **Short history.** Daily data only goes back to June 20, 2026, too short to estimate a trend or see how volatility behaves across a full market cycle.
- **ρ is an assumption, not a measurement.** Measuring it needs buyers' actual prices by region and provider, so it stays a slider.
- **No forward curve.** Forward marks aren't on the free tier, so swaps lock at today's spot price.
- **Point settlement.** Each month settles on one index value. A real contract would settle on the monthly average, as energy swaps do.

## Run it locally

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python -m streamlit run app.py      # the dashboard
python hedge_sim.py                 # the same simulation from the command line (pip install matplotlib for its chart)
python ocpi_pull.py --stats         # pull the latest OCPI data and print summary stats
```

No API key is needed.

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit dashboard |
| `hedge_sim.py` | Calibration and the Monte Carlo hedging simulation |
| `ocpi_pull.py` | Pulls OCPI history from Ornn's public API and merges it into the CSV |
| `data/ocpi_history.csv` | The accumulated daily index history |
| `.github/workflows/ocpi_daily.yml` | The weekday data pull |

---

An independent demo built on Ornn's free public API, not affiliated with or endorsed by Ornn. Not investment advice.
