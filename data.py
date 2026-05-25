"""
WRDS/CRSP data pipeline for S&P 500 daily stock data.

Requires:
    pip install wrds pandas numpy

WRDS tables used:
    crsp.msp500list  — point-in-time S&P 500 membership (permno, start, ending)
    crsp.dsf         — daily stock file (prc, ret, vol, shrout, openprc, askhi, bidlo)
    crsp.msenames    — security name/ticker lookup
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
START_DATE       = "2000-01-01"
END_DATE         = "2024-12-31"
TOP_N_STOCKS     = 30          # use top-N by average market cap
MIN_PRICE        = 5.0         # drop penny stocks
CACHE_DIR        = os.path.join(os.path.dirname(__file__), "cache")


# ---------------------------------------------------------------------------
# WRDS loader
# ---------------------------------------------------------------------------
class WRDSDataLoader:
    """Loads S&P 500 constituent data from WRDS/CRSP."""

    def __init__(self):
        try:
            import wrds
            self.db = wrds.Connection()
        except ImportError:
            raise ImportError("wrds package not installed. Run: pip install wrds")
        os.makedirs(CACHE_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    def get_sp500_constituents(self, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
        """
        Returns all permnos that were ever in the S&P 500 between start and end.
        Columns: permno, start, ending
        """
        cache_path = os.path.join(CACHE_DIR, "sp500_members.parquet")
        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        df = self.db.raw_sql(f"""
            SELECT permno, start, ending
            FROM crsp.msp500list
            WHERE start <= '{end}'
              AND (ending >= '{start}' OR ending IS NULL)
            ORDER BY permno, start
        """, date_cols=["start", "ending"])
        df.to_parquet(cache_path)
        return df

    # ------------------------------------------------------------------
    def get_daily_data(
        self,
        permnos: list[int],
        start: str = START_DATE,
        end: str   = END_DATE,
    ) -> pd.DataFrame:
        """
        Fetches CRSP daily stock file for the given permnos.

        Returns tidy DataFrame with columns:
            permno, date, ticker, prc, openprc, askhi, bidlo, vol, shrout, ret
        Absolute value of prc is used (negative = closing bid/ask average).
        """
        cache_path = os.path.join(CACHE_DIR, "daily_raw.parquet")
        if os.path.exists(cache_path):
            return pd.read_parquet(cache_path)

        permno_str = ", ".join(str(p) for p in permnos)
        df = self.db.raw_sql(f"""
            SELECT d.permno,
                   d.date,
                   n.ticker,
                   ABS(d.prc)    AS prc,
                   d.openprc,
                   d.askhi,
                   d.bidlo,
                   d.vol,
                   d.shrout,
                   d.ret
            FROM crsp.dsf d
            JOIN crsp.msenames n
                ON  d.permno   = n.permno
                AND n.namedt   <= d.date
                AND (n.nameendt >= d.date OR n.nameendt IS NULL)
            WHERE d.permno IN ({permno_str})
              AND d.date BETWEEN '{start}' AND '{end}'
            ORDER BY d.permno, d.date
        """, date_cols=["date"])
        df.to_parquet(cache_path)
        return df

    # ------------------------------------------------------------------
    def close(self):
        self.db.close()


# ---------------------------------------------------------------------------
# Point-in-time top-N selection (no look-ahead bias)
# ---------------------------------------------------------------------------
def select_top_n_at_date(
    raw: pd.DataFrame,
    members: pd.DataFrame,
    as_of_date,
    top_n: int = TOP_N_STOCKS,
    min_price: float = MIN_PRICE,
) -> tuple[list[int], list[str]]:
    """
    Select top-N S&P 500 members by average market cap using only data
    available up to as_of_date.  No future information is used.

    Returns (permnos, tickers).
    """
    as_of = pd.Timestamp(as_of_date)

    # Stocks actually in the S&P 500 on as_of_date
    in_index = members[
        (members["start"] <= as_of) &
        ((members["ending"] >= as_of) | members["ending"].isna())
    ]["permno"].unique()

    sub = raw[(raw["permno"].isin(in_index)) & (raw["date"] <= as_of)].copy()

    # Drop penny stocks
    min_ok = sub.groupby("permno")["prc"].min()
    sub = sub[sub["permno"].isin(min_ok[min_ok >= min_price].index)]

    # Require >= 80% of trading days present up to as_of_date
    n_days   = sub.groupby("permno")["date"].nunique()
    max_days = n_days.max()
    sub = sub[sub["permno"].isin(n_days[n_days >= 0.80 * max_days].index)]

    if sub.empty:
        return [], []

    # Rank by average market cap over the trailing 12 months
    sub["mcap"] = sub["prc"] * sub["shrout"]
    cutoff = as_of - pd.DateOffset(days=365)
    recent = sub[sub["date"] >= cutoff]
    avg_mcap = recent.groupby("permno")["mcap"].mean().sort_values(ascending=False)
    chosen = avg_mcap.head(top_n).index.tolist()

    if not chosen:
        return [], []

    ticker_map = (
        sub[sub["permno"].isin(chosen)]
        .sort_values("date")
        .groupby("permno")["ticker"]
        .last()
    )
    return chosen, ticker_map.values.tolist()


# ---------------------------------------------------------------------------
# Pivot to wide OHLCV panel
# ---------------------------------------------------------------------------
def pivot_ohlcv(raw: pd.DataFrame, chosen_permnos: list[int]) -> pd.DataFrame:
    """
    Returns a wide DataFrame indexed by date.
    Multi-level columns: (field, ticker)  e.g. ('close', 'AAPL')
    Fields: open, high, low, close, volume, ret
    """
    sub = raw[raw["permno"].isin(chosen_permnos)].copy()
    # Use last ticker per permno
    ticker_map = sub.sort_values("date").groupby("permno")["ticker"].last()
    sub["ticker"] = sub["permno"].map(ticker_map)

    field_map = {
        "prc":     "close",
        "openprc": "open",
        "askhi":   "high",
        "bidlo":   "low",
        "vol":     "volume",
        "ret":     "ret",
    }

    dfs = {}
    for src, dst in field_map.items():
        pivot = sub.pivot(index="date", columns="ticker", values=src)
        pivot.columns = pd.MultiIndex.from_product([[dst], pivot.columns])
        dfs[dst] = pivot

    panel = pd.concat(dfs.values(), axis=1).sort_index()
    panel.ffill(inplace=True)     # fill non-trading days / missing
    panel.dropna(inplace=True)
    return panel


# ---------------------------------------------------------------------------
# Point-in-time membership mask
# ---------------------------------------------------------------------------
def membership_mask(members: pd.DataFrame, dates: pd.DatetimeIndex, permnos: list[int]) -> pd.DataFrame:
    """
    Returns a boolean DataFrame (dates × permnos) indicating whether each
    stock was in the S&P 500 on each date.  Uses the actual crsp.msp500list.
    """
    mask = pd.DataFrame(False, index=dates, columns=permnos)
    for _, row in members.iterrows():
        start  = row["start"]
        ending = row["ending"] if pd.notna(row["ending"]) else dates[-1]
        if row["permno"] in mask.columns:
            mask.loc[start:ending, row["permno"]] = True
    return mask


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------
def load_data(
    start: str = START_DATE,
    end: str   = END_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (raw, members) — the full CRSP tidy data for every stock that
    was ever in the S&P 500, plus the point-in-time membership table.

    Stock selection is done separately via select_top_n_at_date() so that
    no future information leaks into the chosen universe.
    """
    members_cache = os.path.join(CACHE_DIR, "sp500_members.parquet")
    raw_cache     = os.path.join(CACHE_DIR, "daily_raw.parquet")

    if os.path.exists(members_cache) and os.path.exists(raw_cache):
        members = pd.read_parquet(members_cache)
        raw     = pd.read_parquet(raw_cache)
    else:
        loader  = WRDSDataLoader()
        members = loader.get_sp500_constituents(start, end)
        all_permnos = members["permno"].unique().tolist()
        raw     = loader.get_daily_data(all_permnos, start, end)
        loader.close()

    return raw, members
