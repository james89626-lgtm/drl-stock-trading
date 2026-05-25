"""
Risk-free rate loader using 3-month T-bill (^IRX from yfinance).

^IRX is the 13-week (3-month) T-bill annualised yield in percent.
Converts to daily rate: (yield / 100) / 252.
"""

import os
import numpy as np
import pandas as pd

_CACHE = os.path.join(os.path.dirname(__file__), "cache", "risk_free.parquet")


def _fetch_irx(start: str, end: str) -> pd.Series:
    import yfinance as yf
    raw = yf.download("^IRX", start=start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise RuntimeError("yfinance returned empty data for ^IRX")
    close = raw["Close"]
    if hasattr(close.columns, "__iter__") and not isinstance(close, pd.Series):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index)
    return close.rename("irx_pct")


def load_risk_free(start: str, end: str) -> pd.Series:
    """
    Returns daily risk-free rate (annualised / 252) aligned to calendar days
    between start and end.  Gaps (weekends/holidays) are forward-filled.
    Result is a pd.Series indexed by date.
    """
    if os.path.exists(_CACHE):
        cached = pd.read_parquet(_CACHE)["irx_pct"]
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if cached.index.min() <= s and cached.index.max() >= e:
            irx = cached.loc[s:e]
        else:
            irx = _fetch_irx(start, end)
            _save(irx)
    else:
        irx = _fetch_irx(start, end)
        _save(irx)

    # Forward-fill over weekends/holidays
    all_days = pd.date_range(start, end, freq="D")
    irx = irx.reindex(all_days).ffill().bfill()

    # Convert annualised percent → daily decimal
    return irx / 100.0 / 252.0


def _save(series: pd.Series):
    os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
    series.to_frame().to_parquet(_CACHE)


def align_rf(daily_rf: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """
    Reindex daily_rf to `dates`, forward-fill any gaps, return as ndarray.
    Used to align the risk-free series to the portfolio's trading dates.
    """
    aligned = daily_rf.reindex(dates).ffill().bfill()
    return aligned.to_numpy(dtype=np.float64)
