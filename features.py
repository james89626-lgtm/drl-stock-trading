"""
Technical indicators and turbulence index.

Indicators match those in Yang et al. (2020):
    MACD  — 12/26/9 EMA crossover signal
    RSI   — 14-period relative strength index
    CCI   — 40-period commodity channel index
    ADX   — 14-period average directional index

Turbulence index (Mahalanobis distance):
    turbulence_t = (r_t - mu)' Sigma^{-1} (r_t - mu)
    where r_t = vector of daily returns at time t
          mu  = historical mean (up to t)
          Sigma = historical covariance (up to t)
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Single-stock indicator helpers
# ---------------------------------------------------------------------------
def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast   = close.ewm(span=fast,   adjust=False).mean()
    ema_slow   = close.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - signal_line   # histogram (divergence from signal)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta).clip(lower=0).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 40) -> pd.Series:
    tp  = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma) / (0.015 * mad)


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Welles Wilder's ADX (trend strength, not direction)."""
    up_np   = high.diff().fillna(0).to_numpy(dtype=float)
    down_np = (-low.diff()).fillna(0).to_numpy(dtype=float)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)

    plus_dm  = pd.Series(np.where((up_np > down_np)   & (up_np > 0),   up_np,   0.0), index=close.index)
    minus_dm = pd.Series(np.where((down_np > up_np)   & (down_np > 0), down_np, 0.0), index=close.index)

    atr      = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm(alpha=1/period,  adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1/period, adjust=False).mean()


# ---------------------------------------------------------------------------
# Add all indicators to the panel
# ---------------------------------------------------------------------------
def add_technical_indicators(panel: pd.DataFrame) -> pd.DataFrame:
    """
    panel has MultiLevel columns: (field, ticker)
    Adds ('macd', ticker), ('rsi', ticker), ('cci', ticker), ('adx', ticker).
    Returns extended panel (same index, extra columns).
    """
    tickers = panel["close"].columns.tolist()
    extras = {}
    for ticker in tickers:
        close = panel["close"][ticker]
        high  = panel["high"][ticker]
        low   = panel["low"][ticker]

        extras[("macd", ticker)] = _macd(close)
        extras[("rsi",  ticker)] = _rsi(close)
        extras[("cci",  ticker)] = _cci(high, low, close)
        extras[("adx",  ticker)] = _adx(high, low, close)

    extra_df = pd.DataFrame(extras, index=panel.index)
    extra_df.columns = pd.MultiIndex.from_tuples(extra_df.columns)
    return pd.concat([panel, extra_df], axis=1)


# ---------------------------------------------------------------------------
# Turbulence index (Mahalanobis distance of return vector)
# ---------------------------------------------------------------------------
def compute_turbulence(
    panel: pd.DataFrame,
    lookback: int = 252,
) -> pd.Series:
    """
    For each date t, compute:
        turbulence_t = (r_t - mu)' Sigma^{-1} (r_t - mu)

    where mu and Sigma are estimated from the trailing `lookback` days.
    Returns a Series indexed by date (NaN for the first `lookback` rows).
    """
    ret = panel["ret"].copy()   # shape (T, N)
    turbulence = pd.Series(np.nan, index=ret.index)

    for i in range(lookback, len(ret)):
        hist = ret.iloc[i - lookback : i].to_numpy(dtype=np.float64, na_value=0.0)  # (lookback, N)
        r_t  = ret.iloc[i].to_numpy(dtype=np.float64, na_value=0.0)                 # (N,)
        mu     = hist.mean(axis=0)
        sigma  = np.cov(hist, rowvar=False)

        # Regularise covariance to avoid singular matrix
        sigma += np.eye(sigma.shape[0]) * 1e-6

        try:
            sigma_inv = np.linalg.inv(sigma)
            diff = r_t - mu
            turb = float(diff @ sigma_inv @ diff)
        except np.linalg.LinAlgError:
            turb = 0.0

        turbulence.iloc[i] = turb

    return turbulence


# ---------------------------------------------------------------------------
# Turbulence threshold (99th percentile of training period)
# ---------------------------------------------------------------------------
def turbulence_threshold(turbulence: pd.Series, train_end_idx: int, pct: float = 0.99) -> float:
    return float(turbulence.iloc[:train_end_idx].quantile(pct))
