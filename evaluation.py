"""
Portfolio performance metrics.

All functions accept a list or 1-D array of portfolio values (dollar amounts).
"""

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def _daily_returns(portfolio_values: np.ndarray) -> np.ndarray:
    pv = np.asarray(portfolio_values, dtype=np.float64)
    return np.diff(pv) / pv[:-1]


def total_return(portfolio_values) -> float:
    pv = np.asarray(portfolio_values)
    return (pv[-1] - pv[0]) / pv[0]


def annual_return(portfolio_values, n_days: int | None = None) -> float:
    pv   = np.asarray(portfolio_values)
    days = n_days or (len(pv) - 1)
    r    = (pv[-1] / pv[0]) ** (TRADING_DAYS / days) - 1
    return r


def _excess_returns(dr: np.ndarray, risk_free) -> np.ndarray:
    """Subtract daily risk-free rate from daily returns.
    risk_free may be a scalar annualised rate or an array of daily rates.
    """
    if np.isscalar(risk_free):
        return dr - risk_free / TRADING_DAYS
    rf = np.asarray(risk_free, dtype=np.float64)
    # rf may be daily rates already (from risk_free.py) or annualised scalar
    n = min(len(dr), len(rf))
    return dr[:n] - rf[:n]


def sharpe_ratio(portfolio_values, risk_free=0.0) -> float:
    dr = _daily_returns(portfolio_values)
    excess = _excess_returns(dr, risk_free)
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))


def sortino_ratio(portfolio_values, risk_free=0.0) -> float:
    dr       = _daily_returns(portfolio_values)
    excess   = _excess_returns(dr, risk_free)
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return np.inf
    return float(excess.mean() / downside.std() * np.sqrt(TRADING_DAYS))


def max_drawdown(portfolio_values) -> float:
    pv      = np.asarray(portfolio_values, dtype=np.float64)
    running = np.maximum.accumulate(pv)
    dd      = (pv - running) / running
    return float(dd.min())


def calmar_ratio(portfolio_values, n_days: int | None = None) -> float:
    mdd = max_drawdown(portfolio_values)
    if mdd == 0:
        return np.inf
    return annual_return(portfolio_values, n_days) / abs(mdd)


def volatility(portfolio_values) -> float:
    dr = _daily_returns(portfolio_values)
    return float(dr.std() * np.sqrt(TRADING_DAYS))


def summarise(
    portfolio_values,
    label: str = "Strategy",
    n_days: int | None = None,
    risk_free=0.0,
) -> dict:
    return {
        "Label":          label,
        "Total Return":   f"{total_return(portfolio_values):.2%}",
        "Annual Return":  f"{annual_return(portfolio_values, n_days):.2%}",
        "Volatility":     f"{volatility(portfolio_values):.2%}",
        "Sharpe Ratio":   f"{sharpe_ratio(portfolio_values, risk_free):.3f}",
        "Sortino Ratio":  f"{sortino_ratio(portfolio_values, risk_free):.3f}",
        "Max Drawdown":   f"{max_drawdown(portfolio_values):.2%}",
        "Calmar Ratio":   f"{calmar_ratio(portfolio_values, n_days):.3f}",
    }
