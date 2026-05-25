"""
Ensemble strategy (Yang et al. 2020, Section IV-C).

Every quarter:
    1. Retrain A2C, PPO, DDPG on all available training data.
    2. Evaluate each agent on the previous quarter (validation window).
    3. Select the agent with the highest Sharpe ratio.
    4. Deploy that agent for the next quarter.

The portfolio value series is assembled by concatenating quarterly deployment
windows, so it is one continuous equity curve.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from env import StockTradingEnv, build_env_arrays
from agents import (train_a2c, train_ppo, train_ddpg, run_model,
                    A2C_TIMESTEPS_DEFAULT, PPO_TIMESTEPS_DEFAULT, DDPG_TIMESTEPS_DEFAULT)
from evaluation import sharpe_ratio
from features import turbulence_threshold, add_technical_indicators, compute_turbulence
from data import select_top_n_at_date, pivot_ohlcv, TOP_N_STOCKS
from risk_free import load_risk_free, align_rf

QUARTER_MONTHS = 3
VAL_QUARTER    = 1

_CACHE_DIR = Path(__file__).parent / "cache"


def _quarter_cache_path(q_start: pd.Timestamp) -> Path:
    return _CACHE_DIR / f"q_data_{q_start.date()}.pkl"


def _build_quarter_data(
    raw: pd.DataFrame,
    members: pd.DataFrame,
    q_start: pd.Timestamp,
    top_n: int,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Build the full-history panel, indicators, and turbulence for the top-N
    S&P 500 members as of q_start.  Result is cached per quarter so subsequent
    runs skip recomputation.
    """
    cache_path = _quarter_cache_path(q_start)
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    # Try q_start; if CRSP membership data is sparse (common near data cut-off),
    # fall back up to 6 months earlier to get a valid universe.
    permnos, tickers = [], []
    for months_back in [0, 3, 6]:
        as_of = q_start - pd.DateOffset(months=months_back)
        permnos, tickers = select_top_n_at_date(raw, members, as_of, top_n)
        if permnos:
            break

    if not permnos:
        raise ValueError(f"No qualifying stocks found near {q_start.date()} "
                         f"— CRSP membership data may not cover this period.")

    panel = pivot_ohlcv(raw, permnos)

    if panel.empty or "close" not in panel.columns.get_level_values(0):
        raise ValueError(f"Empty/malformed panel for {q_start.date()}")

    panel = add_technical_indicators(panel)
    panel.dropna(inplace=True)
    turb  = compute_turbulence(panel)

    # Drop any tickers not present in the panel (e.g. delisted/renamed stocks
    # that CRSP still lists by their old ticker in the membership table).
    available = panel["close"].columns.tolist()
    tickers   = [t for t in tickers if t in available]

    result = (panel, turb, tickers)
    _CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    return result


# ---------------------------------------------------------------------------
# Helpers to slice the panel by date range
# ---------------------------------------------------------------------------
def _slice(panel: pd.DataFrame, turbulence: pd.Series, start, end) -> tuple:
    mask = (panel.index >= start) & (panel.index < end)
    return panel.loc[mask], turbulence.loc[mask]


def _quarterly_ends(start_date: pd.Timestamp, end_date: pd.Timestamp) -> list[pd.Timestamp]:
    """Returns list of quarter-end dates from start_date to end_date."""
    dates = []
    d = start_date + relativedelta(months=QUARTER_MONTHS)
    while d <= end_date:
        dates.append(d)
        d += relativedelta(months=QUARTER_MONTHS)
    if dates[-1] < end_date:
        dates.append(end_date)
    return dates


# ---------------------------------------------------------------------------
# Main ensemble runner
# ---------------------------------------------------------------------------
def run_ensemble(
    raw:             pd.DataFrame,
    members:         pd.DataFrame,
    train_end:       str,
    test_end:        str,
    a2c_timesteps:   int  = A2C_TIMESTEPS_DEFAULT,
    ppo_timesteps:   int  = PPO_TIMESTEPS_DEFAULT,
    ddpg_timesteps:  int  = DDPG_TIMESTEPS_DEFAULT,
    top_n:           int  = TOP_N_STOCKS,
    verbose:         bool = True,
) -> dict:
    """
    Rolling quarterly ensemble with dynamic constituent selection.

    At each quarter the top-N S&P 500 members are selected using only
    data available at that quarter's start date (no look-ahead bias).
    Agents are retrained from scratch on the new universe each quarter.

    Parameters
    ----------
    raw            : full tidy CRSP daily data for all historical S&P 500 members
    members        : crsp.msp500list membership table (permno, start, ending)
    train_end      : ISO date — end of the initial training window
    test_end       : ISO date — end of the deployment horizon
    a2c_timesteps  : training steps for A2C per quarter
    ppo_timesteps  : training steps for PPO per quarter
    ddpg_timesteps : training steps for DDPG per quarter
    top_n          : number of stocks to trade each quarter

    Returns
    -------
    dict with keys: dates, portfolio_values, agent_selections, per_agent_values
    """
    train_end_dt = pd.Timestamp(train_end)
    test_end_dt  = pd.Timestamp(test_end)

    # Load rf starting one quarter before train_end to cover first validation window
    rf_start = train_end_dt - relativedelta(months=QUARTER_MONTHS)
    daily_rf = load_risk_free(str(rf_start.date()), str(test_end_dt.date()))

    quarter_dates = _quarterly_ends(train_end_dt, test_end_dt)

    all_pv           = []
    all_dates        = []
    agent_selections = []
    per_agent_values = {}

    q_start        = train_end_dt
    last_valid_data = None   # fallback when CRSP membership data runs out
    prev_models    = {"A2C": None, "PPO": None, "DDPG": None}  # warm-start

    for q_end in quarter_dates:
        if verbose:
            print(f"  Quarter {q_start.date()} → {q_end.date()}", end="", flush=True)

        # ---- Build panel + turbulence for top-N current members ----
        try:
            panel, turbulence, tickers = _build_quarter_data(raw, members, q_start, top_n)
            # Guard against stale caches that include delisted/renamed tickers
            available = panel["close"].columns.tolist()
            tickers   = [t for t in tickers if t in available]
            last_valid_data = (panel, turbulence, tickers)
        except ValueError as e:
            if last_valid_data is not None:
                if verbose:
                    print(f"\n  [INFO] CRSP membership gap — reusing last valid universe", end="", flush=True)
                panel, turbulence, tickers = last_valid_data
            else:
                if verbose:
                    print(f"\n  [WARN] Skipping — {e}")
                q_start = q_end
                continue

        # ---- Turbulence threshold from the training portion ----
        train_p, train_t = _slice(panel, turbulence, panel.index[0], q_start)
        turb_thresh = turbulence_threshold(turbulence, len(train_p))

        # ---- Validation window: previous quarter ----
        val_start = q_start - relativedelta(months=QUARTER_MONTHS)
        val_p,    val_t    = _slice(panel, turbulence, val_start, q_start)

        # ---- Deployment window ----
        deploy_p, deploy_t = _slice(panel, turbulence, q_start, q_end)

        if len(train_p) < 252 or len(deploy_p) < 2:
            q_start = q_end
            continue

        # ---- Build environments ----
        train_env     = build_env_arrays(train_p,  tickers, train_t,  turb_thresh)
        val_env_fn    = lambda: build_env_arrays(val_p,    tickers, val_t,    turb_thresh)
        deploy_env_fn = lambda: build_env_arrays(deploy_p, tickers, deploy_t, turb_thresh)

        # ---- Train all three agents (warm-start from previous quarter) ----
        a2c_model  = train_a2c(train_env,  a2c_timesteps,  prev_model=prev_models["A2C"])
        ppo_model  = train_ppo(train_env,  ppo_timesteps,  prev_model=prev_models["PPO"])
        ddpg_model = train_ddpg(train_env, ddpg_timesteps, prev_model=prev_models["DDPG"])

        # ---- Evaluate on validation window ----
        # Use average rf over the validation period as a scalar for agent selection
        val_rf_arr = align_rf(daily_rf, val_p.index)
        val_rf_scalar = float(val_rf_arr.mean()) * 252  # back to annualised for sharpe_ratio

        val_sharpes = {}
        for name, model in [("A2C", a2c_model), ("PPO", ppo_model), ("DDPG", ddpg_model)]:
            val_sharpes[name] = sharpe_ratio(run_model(model, val_env_fn()), val_rf_scalar)

        best_name  = max(val_sharpes, key=val_sharpes.get)
        best_model = {"A2C": a2c_model, "PPO": ppo_model, "DDPG": ddpg_model}[best_name]

        if verbose:
            sharpe_str = "  |  ".join(f"{n}: {v:.2f}" for n, v in val_sharpes.items())
            print(f"  →  Selected: {best_name}  ({sharpe_str})")

        agent_selections.append((q_start, best_name))

        # ---- Deploy best agent ----
        deploy_pv = run_model(best_model, deploy_env_fn())

        # Stitch portfolio value to previous quarter
        if all_pv:
            scale = all_pv[-1] / deploy_pv[0]
            deploy_pv = [v * scale for v in deploy_pv]

        all_pv.extend(deploy_pv[1:] if all_pv else deploy_pv)
        all_dates.extend(deploy_p.index[1:] if all_dates else deploy_p.index)

        # Per-agent deployment values
        per_agent_pv = {}
        for name, model in [("A2C", a2c_model), ("PPO", ppo_model), ("DDPG", ddpg_model)]:
            per_agent_pv[name] = run_model(model, deploy_env_fn())
        per_agent_values[str(q_start.date())] = per_agent_pv

        # Save models for warm-starting next quarter
        prev_models = {"A2C": a2c_model, "PPO": ppo_model, "DDPG": ddpg_model}

        q_start = q_end

    return {
        "dates":            pd.DatetimeIndex(all_dates[: len(all_pv)]),
        "portfolio_values": np.array(all_pv),
        "agent_selections": agent_selections,
        "per_agent_values": per_agent_values,
    }


# ---------------------------------------------------------------------------
# Buy-and-hold baseline (equal-weight S&P 500 constituents)
# ---------------------------------------------------------------------------
def buy_and_hold_baseline(
    raw:             pd.DataFrame,
    members:         pd.DataFrame,
    initial_balance: float,
    start:           str,
    end:             str,
    top_n:           int = TOP_N_STOCKS,
) -> np.ndarray:
    """
    Equal-weight buy-and-hold of the top-N S&P 500 members selected as of
    `start` (point-in-time, no look-ahead).  Shares are bought once on the
    first day and held unchanged through `end`.
    """
    permnos, tickers = select_top_n_at_date(raw, members, start, top_n)
    panel = pivot_ohlcv(raw, permnos)
    sub   = panel.loc[start:end, "close"][tickers]
    prices_np   = sub.to_numpy(dtype=np.float64, na_value=0.0)
    weights     = np.ones(len(tickers)) / len(tickers)
    shares      = (initial_balance * weights) / prices_np[0]
    return prices_np @ shares


# ---------------------------------------------------------------------------
# Passive baselines: equal-weight and value-weight, with/without quarterly rebal
# ---------------------------------------------------------------------------
def passive_baselines(
    raw:             pd.DataFrame,
    members:         pd.DataFrame,
    initial_balance: float,
    start:           str,
    end:             str,
    top_n:           int = TOP_N_STOCKS,
    tc:              float = 0.001,
) -> dict[str, np.ndarray]:
    """
    Returns four passive portfolio value series (same universe as buy_and_hold_baseline):
        Equal-Weight  (no rebal)
        Equal-Weight  (qtrly rebal)
        Value-Weight  (no rebal)
        Value-Weight  (qtrly rebal)
    Value weights use CRSP shrout × price as market-cap proxy.
    """
    permnos, tickers = select_top_n_at_date(raw, members, start, top_n)
    panel  = pivot_ohlcv(raw, permnos)

    # Drop any tickers not present in the panel (delisted/renamed stocks)
    available = panel["close"].columns.tolist()
    pairs     = [(p, t) for p, t in zip(permnos, tickers) if t in available]
    permnos, tickers = zip(*pairs) if pairs else ([], [])
    permnos, tickers = list(permnos), list(tickers)

    prices = panel.loc[start:end, "close"][tickers]

    # Build market-cap proxy from CRSP shrout (shares outstanding, thousands)
    perm_to_ticker = dict(zip(permnos, tickers))
    raw_sub = raw[raw["permno"].isin(permnos)].copy()
    raw_sub["ticker"] = raw_sub["permno"].map(perm_to_ticker)
    shrout_df = (
        raw_sub.pivot(index="date", columns="ticker", values="shrout")
               .reindex(prices.index).ffill().bfill()[tickers]
    )
    mcap_df = prices * shrout_df   # relative mcap (shrout units cancel in weights)

    rebal_dates = set(pd.date_range(start, end, freq="QS").strftime("%Y-%m-%d"))
    start_str   = pd.Timestamp(start).strftime("%Y-%m-%d")

    def _run(weight_fn, rebalance: bool) -> np.ndarray:
        holdings = pd.Series(0.0, index=tickers, dtype=np.float64)
        balance  = initial_balance
        pv_list  = []

        for i, (date, row_p) in enumerate(prices.iterrows()):
            # First trading day triggers the initial purchase regardless of date string
            do_rebal = (i == 0) or \
                       (rebalance and date.strftime("%Y-%m-%d") in rebal_dates)

            if do_rebal:
                port_val = balance + (holdings * row_p).sum()
                weights  = weight_fn(row_p, mcap_df.loc[date])
                targets  = weights * port_val
                turnover = (targets - holdings * row_p).abs().sum() / 2
                net_val  = port_val - turnover * tc
                holdings = weight_fn(row_p, mcap_df.loc[date]) * net_val / row_p
                balance  = 0.0

            pv_list.append(balance + (holdings * row_p).sum())

        return np.array(pv_list)

    _MAX_WEIGHT = 0.15   # cap any single stock at 15% to guard against CRSP shrout errors

    def w_equal(p, m):
        return pd.Series(1.0 / len(p), index=p.index)

    def w_value(p, m):
        raw_w = m.fillna(p)
        raw_w = raw_w / raw_w.sum()
        # Iteratively redistribute weight above the cap to the remaining stocks
        for _ in range(20):
            excess = (raw_w - _MAX_WEIGHT).clip(lower=0)
            if excess.sum() < 1e-9:
                break
            raw_w = raw_w.clip(upper=_MAX_WEIGHT)
            raw_w = raw_w / raw_w.sum()
        return raw_w

    return {
        "Equal-Weight (no rebal)":    _run(w_equal, False),
        "Equal-Weight (qtrly rebal)": _run(w_equal, True),
        "Value-Weight (no rebal)":    _run(w_value, False),
        "Value-Weight (qtrly rebal)": _run(w_value, True),
    }
