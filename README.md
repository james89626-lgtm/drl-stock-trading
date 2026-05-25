# Deep Reinforcement Learning for Automated Stock Trading — Ensemble Strategy

Replication of [Yang et al. (2020)](https://doi.org/10.1145/3383455.3422540) using S&P 500 data (2000–2024) sourced from WRDS/CRSP.

## Overview

The strategy trains three DRL agents (A2C, PPO, DDPG) every quarter on a growing historical window and deploys whichever agent achieved the highest Sharpe ratio in the preceding quarter — the "ensemble" approach. The implementation follows the paper's methodology with two key departures:

- **Universe**: Top-30 S&P 500 stocks by rolling 12-month market cap (point-in-time, no look-ahead bias), rather than a fixed 2016 DJIA snapshot.
- **Actions**: Dollar-based continuous actions (`action_i × portfolio_value / N`), eliminating share-price dependence.

## Results (January 2019 – December 2024)

| Strategy | Cum. Return | Ann. Return | Volatility | Sharpe | MDD |
|---|---|---|---|---|---|
| **DRL Ensemble** | **60.0%** | **8.3%** | **16.1%** | **0.428** | **−20.6%** |
| S&P 500 (^GSPC) | 135.3% | 15.4% | 20.1% | 0.693 | −33.9% |
| Equal-Weight (no rebal) | 55.6% | 7.8% | 20.0% | 0.355 | −29.3% |
| Equal-Weight (qtrly rebal) | 97.3% | 12.2% | 18.6% | 0.579 | −29.2% |
| Value-Weight (no rebal) | 36.3% | 5.4% | 19.9% | 0.244 | −33.6% |

The DRL ensemble achieves the lowest maximum drawdown (−20.6%) and lowest volatility (16.1%) of all strategies, confirming that the turbulence guard provides meaningful downside protection.

## Project Structure

```
.
├── main.py            # Entry point — runs the full pipeline
├── data.py            # WRDS/CRSP data loader and universe selection
├── env.py             # Gymnasium stock trading environment
├── agents.py          # A2C, PPO, DDPG wrappers (stable-baselines3)
├── ensemble.py        # Quarterly rolling ensemble strategy
├── features.py        # Technical indicators (MACD, RSI, CCI, ADX) and turbulence index
├── evaluation.py      # Performance metrics (Sharpe, Sortino, MDD, Calmar)
├── plots.py           # Portfolio, drawdown, agent-selection, and Sharpe history plots
├── risk_free.py       # Daily risk-free rate loader (3-month T-bill)
├── requirements.txt   # Python dependencies
└── results_2019_2024/ # Saved plots and metrics for the primary test period
```

## Installation

```bash
pip install -r requirements.txt
```

WRDS access is required to download data. On first run the data is fetched and cached as Parquet files in `cache/`; subsequent runs load from cache.

```bash
# Install the WRDS Python package separately
pip install wrds
```

## Usage

```bash
python main.py
```

The script will:
1. Load S&P 500 constituent and daily price data from WRDS/CRSP (cached after first run).
2. Run the rolling quarterly ensemble (A2C: 50k steps, PPO: 50k steps, DDPG: 10k steps).
3. Compute performance metrics vs. passive benchmarks and the S&P 500 index.
4. Save plots and a metrics CSV to `results_2019_2024/`.

Key parameters in `main.py`:

| Parameter | Default | Description |
|---|---|---|
| `TRAIN_END` | `2019-01-01` | Start of the deployment period |
| `A2C_STEPS` | `50,000` | Training timesteps for A2C per quarter |
| `PPO_STEPS` | `50,000` | Training timesteps for PPO per quarter |
| `DDPG_STEPS` | `10,000` | Training timesteps for DDPG per quarter |

## Environment

| Item | Detail |
|---|---|
| State space | 181-dim: `[balance, close×30, holdings×30, MACD×30, RSI×30, CCI×30, ADX×30]` |
| Action space | Continuous `[−1, 1]^30` — dollar fraction per stock |
| Reward | Change in portfolio value (Δ PV / PV) |
| Turbulence guard | Full liquidation when Mahalanobis distance exceeds 99th-percentile threshold |
| Transaction cost | 0.1% per trade |
| Initial balance | $1,000,000 |

## Reference

Yang, H., Liu, X.-Y., Zhong, S., and Walid, A. (2020). Deep reinforcement learning for automated stock trading: An ensemble strategy. *ACM International Conference on AI in Finance (ICAIF '20)*. https://doi.org/10.1145/3383455.3422540
