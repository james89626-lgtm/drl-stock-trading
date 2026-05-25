"""
Deep Reinforcement Learning for Automated Stock Trading — Ensemble Strategy
Replication of Yang et al. (2020) using S&P 500 (2000–2026) via WRDS/CRSP.

Methodology:
    1. Fetch point-in-time S&P 500 constituents from CRSP (crsp.msp500list).
    2. Select top-30 stocks by average market cap over the full sample period.
    3. Compute technical indicators: MACD, RSI(14), CCI(40), ADX(14).
    4. Compute rolling turbulence index (Mahalanobis distance of daily returns).
    5. Train A2C, PPO, DDPG agents every quarter on the growing training window.
    6. Select the best agent (highest Sharpe on previous quarter) and deploy it
       for the next quarter — the "ensemble" strategy.
    7. Report annualised return, Sharpe, Sortino, Max Drawdown, Calmar ratio
       vs. equal-weight buy-and-hold baseline.

Usage:
    python main.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import yfinance as yf

from data      import load_data, START_DATE, END_DATE, TOP_N_STOCKS
from ensemble  import run_ensemble, buy_and_hold_baseline, passive_baselines
from evaluation import summarise
from plots     import (plot_portfolio, plot_drawdown,
                       plot_agent_selection, plot_sharpe_history,
                       save_metrics_table)
from env import INITIAL_BALANCE
from risk_free import load_risk_free, align_rf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_END    = "2019-01-01"   # first deployment quarter starts here (~19yr train)
RESULTS_DIR  = Path(__file__).parent / "results"
CACHE_DIR    = Path(__file__).parent / "cache"
A2C_STEPS   =  50_000  # fast batch method
PPO_STEPS   =  50_000  # moderate; ~24 update rounds per quarter
DDPG_STEPS  =  10_000  # 1 grad update/step — expensive; keep low


# ---------------------------------------------------------------------------
def _cache_path(name):
    CACHE_DIR.mkdir(exist_ok=True)
    return CACHE_DIR / name


def _load(name):
    p = _cache_path(name)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


def _save_cache(name, obj):
    with open(_cache_path(name), "wb") as f:
        pickle.dump(obj, f)


# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 65)
    print("DRL Ensemble — S&P 500 (2000–2026)")
    print("=" * 65)

    # -----------------------------------------------------------------------
    # 1. Load data from WRDS (parquet cache used after first run)
    # -----------------------------------------------------------------------
    print("\n[1/4] Loading data from WRDS...")
    raw, members = load_data(start=START_DATE, end=END_DATE)
    n_stocks = raw["permno"].nunique()
    print(f"  Raw rows: {len(raw):,}  |  Unique stocks ever in S&P 500: {n_stocks}")

    # -----------------------------------------------------------------------
    # 2. Run ensemble strategy (per-quarter universe + indicators cached internally)
    # -----------------------------------------------------------------------
    result = _load("ensemble_result.pkl")
    if result is not None:
        print("\n[2/4] Ensemble result loaded from cache.")
    else:
        print(f"\n[2/4] Running ensemble (train until {TRAIN_END}, rolling quarterly)...")
        print(f"  Universe: top-{TOP_N_STOCKS} S&P 500 members re-selected each quarter")
        result = run_ensemble(
            raw            = raw,
            members        = members,
            train_end      = TRAIN_END,
            test_end       = END_DATE,
            a2c_timesteps  = A2C_STEPS,
            ppo_timesteps  = PPO_STEPS,
            ddpg_timesteps = DDPG_STEPS,
            top_n          = TOP_N_STOCKS,
            verbose        = True,
        )
        _save_cache("ensemble_result.pkl", result)

    # -----------------------------------------------------------------------
    # 3. Passive baselines (point-in-time universe at TRAIN_END)
    # -----------------------------------------------------------------------
    print("\n[3/4] Building passive baselines and computing metrics...")
    passives = passive_baselines(
        raw             = raw,
        members         = members,
        initial_balance = INITIAL_BALANCE,
        start           = TRAIN_END,
        end             = END_DATE,
        top_n           = TOP_N_STOCKS,
    )
    # Keep the original equal-weight no-rebal as the primary B&H for plots
    bnh_pv = passives["Equal-Weight (no rebal)"]

    ens_pv = result["portfolio_values"]
    dates  = result["dates"]
    n_days = len(ens_pv) - 1

    # Time-varying daily risk-free rate
    daily_rf = load_risk_free(TRAIN_END, END_DATE)
    ens_rf_arr = align_rf(daily_rf, dates)

    def _passive_rf(pv):
        d = pd.date_range(TRAIN_END, END_DATE, freq="B")[:len(pv)]
        return align_rf(daily_rf, d)

    # S&P 500 index (^GSPC) normalised to INITIAL_BALANCE, truncated to ensemble period
    print("  Downloading S&P 500 (^GSPC)...")
    sp500_raw = yf.download("^GSPC", start=TRAIN_END, end=END_DATE,
                            auto_adjust=True, progress=False)["Close"]
    sp500_raw = sp500_raw.ffill().dropna().squeeze()
    ens_end   = dates[-1]
    sp500_raw = sp500_raw[sp500_raw.index <= ens_end]
    sp500_pv  = sp500_raw.to_numpy(dtype=np.float64)
    sp500_pv  = sp500_pv / sp500_pv[0] * INITIAL_BALANCE
    sp500_dates = pd.DatetimeIndex(sp500_raw.index)

    metrics = [
        summarise(ens_pv,  label="DRL Ensemble",   n_days=n_days, risk_free=ens_rf_arr),
        summarise(sp500_pv, label="S&P 500 (^GSPC)", n_days=len(sp500_pv)-1,
                  risk_free=align_rf(daily_rf, sp500_dates)),
    ] + [
        summarise(pv, label=lbl, n_days=n_days, risk_free=_passive_rf(pv))
        for lbl, pv in passives.items()
    ]

    print("\nPerformance Summary:")
    print("-" * 55)
    for m in metrics:
        print(f"  {m['Label']:20s}")
        for k, v in list(m.items())[1:]:
            print(f"    {k:20s}: {v}")
        print()

    # -----------------------------------------------------------------------
    # [4/4] Save results
    # -----------------------------------------------------------------------
    print("\n[4/4] Saving plots and results...")
    dates = result["dates"]
    plot_portfolio(dates, ens_pv, bnh_pv, result["agent_selections"], str(RESULTS_DIR))
    plot_drawdown(dates, ens_pv, str(RESULTS_DIR))
    plot_agent_selection(result["agent_selections"], str(RESULTS_DIR))
    plot_sharpe_history(result["per_agent_values"], str(RESULTS_DIR))
    save_metrics_table(metrics, str(RESULTS_DIR))
    _save_portfolio_csv(dates, ens_pv, passives, sp500_dates, sp500_pv, RESULTS_DIR)
    print("\nDone. Results saved to:", RESULTS_DIR)


def _save_portfolio_csv(dates, ens_pv, passives: dict, sp500_dates, sp500_pv, output_dir):
    n = min(len(dates), len(ens_pv), *[len(v) for v in passives.values()])
    col_name = lambda s: s.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "")
    data = {"Date": dates[:n], "Ensemble_PV": ens_pv[:n]}
    for lbl, pv in passives.items():
        data[col_name(lbl)] = pv[:n]
    # Align S&P 500 to the ensemble date index
    sp500_series = pd.Series(sp500_pv, index=sp500_dates)
    sp500_aligned = sp500_series.reindex(dates[:n]).ffill().bfill().to_numpy()
    data["SP500"] = sp500_aligned
    df = pd.DataFrame(data)
    path = os.path.join(output_dir, "portfolio_values.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    main()
