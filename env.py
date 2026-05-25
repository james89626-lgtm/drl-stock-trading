"""
Stock trading Gymnasium environment.

State vector (per step):
    [balance/init_balance,
     close_1/init_close_1, ..., close_N/init_close_N,   # normalised prices
     hold_val_1, ..., hold_val_N,                        # holding value / init_balance
     macd_1, ..., macd_N,
     rsi_1/100, ..., rsi_N/100,
     cci_1/300, ..., cci_N/300,
     adx_1/100, ..., adx_N/100]
Total: 1 + 4N features (N stocks).

Action vector: N continuous values in [-1, 1].
    action[i] * (portfolio_value / N) = dollar amount to buy (>0) or sell (<0).
    This keeps each stock's max exposure equal regardless of share price.

Reward: change in total portfolio value (cash + holdings * prices).
Episode terminates at the last date in the data window.
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


INITIAL_BALANCE  = 1_000_000.0   # starting cash ($)
TRANSACTION_COST = 0.001          # 0.1% of trade value


class StockTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        price_array:      np.ndarray,   # shape (T, N)
        indicator_array:  np.ndarray,   # shape (T, 4N): macd,rsi,cci,adx interleaved
        turbulence_array: np.ndarray,   # shape (T,)
        turbulence_thresh: float,
        initial_balance:  float = INITIAL_BALANCE,
        transaction_cost: float = TRANSACTION_COST,
    ):
        super().__init__()
        self.prices       = price_array          # (T, N)
        self.indicators   = indicator_array      # (T, 4N)
        self.turbulence   = turbulence_array     # (T,)
        self.turb_thresh  = turbulence_thresh
        self.T, self.N    = price_array.shape
        self.init_balance = initial_balance
        self.tc           = transaction_cost

        n_obs = 1 + self.N + self.N + 4 * self.N   # balance + prices + holdings + indicators
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.N,), dtype=np.float32
        )

        self._init_prices = price_array[0].copy()
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_idx = 0
        self.balance  = self.init_balance
        self.holdings = np.zeros(self.N, dtype=np.float64)
        self.portfolio_values = [self.init_balance]
        return self._obs(), {}

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        prices = self.prices[self.step_idx]
        ind    = self.indicators[self.step_idx]

        bal_norm   = self.balance / self.init_balance
        price_norm = prices / (self._init_prices + 1e-9)
        # Holdings as fraction of initial balance (price-neutral)
        hold_norm  = (self.holdings * prices) / self.init_balance
        ind_scaled = self._scale_indicators(ind)

        return np.concatenate([[bal_norm], price_norm, hold_norm, ind_scaled]).astype(np.float32)

    def _scale_indicators(self, ind: np.ndarray) -> np.ndarray:
        s = ind.reshape(self.N, 4).astype(np.float32)
        s[:, 0] = np.clip(s[:, 0] / 10.0,  -5.0, 5.0)   # macd
        s[:, 1] = s[:, 1] / 100.0                          # rsi
        s[:, 2] = np.clip(s[:, 2] / 300.0, -3.0, 3.0)    # cci
        s[:, 3] = s[:, 3] / 100.0                          # adx
        return s.flatten()

    # ------------------------------------------------------------------
    def step(self, action: np.ndarray):
        prices = self.prices[self.step_idx]

        # Turbulence guard: liquidate all positions
        if self.turbulence[self.step_idx] > self.turb_thresh:
            self.balance  += np.sum(self.holdings * prices) * (1 - self.tc)
            self.holdings[:] = 0.0
        else:
            portfolio_value  = self.balance + np.sum(self.holdings * prices)
            budget_per_stock = portfolio_value / self.N
            dollar_delta     = action.astype(np.float64) * budget_per_stock

            # --- Sell first (free up cash before buying) ---
            sell_mask = dollar_delta < 0
            if sell_mask.any():
                for i in np.where(sell_mask)[0]:
                    max_sell_dollars = self.holdings[i] * prices[i]
                    sell_dollars = min(-dollar_delta[i], max_sell_dollars)
                    sell_qty     = sell_dollars / (prices[i] + 1e-9)
                    self.balance        += sell_qty * prices[i] * (1 - self.tc)
                    self.holdings[i]    -= sell_qty

            # --- Buy (sequential cash check) ---
            buy_mask = dollar_delta > 0
            if buy_mask.any():
                for i in np.where(buy_mask)[0]:
                    if self.balance <= 0:
                        break
                    buy_dollars = min(dollar_delta[i], self.balance)
                    buy_qty     = buy_dollars / (prices[i] * (1 + self.tc) + 1e-9)
                    cost        = buy_qty * prices[i] * (1 + self.tc)
                    self.balance        -= cost
                    self.holdings[i]    += buy_qty

        portfolio_value = self.balance + np.sum(self.holdings * prices)
        prev_value      = self.portfolio_values[-1]
        reward          = (portfolio_value - prev_value) / prev_value
        self.portfolio_values.append(portfolio_value)

        self.step_idx += 1
        terminated = self.step_idx >= self.T - 1
        obs = self._obs() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, reward, terminated, False, {"portfolio_value": portfolio_value}

    # ------------------------------------------------------------------
    def portfolio_value(self) -> float:
        prices = self.prices[self.step_idx]
        return self.balance + np.sum(self.holdings * prices)

    def render(self):
        pass


# ---------------------------------------------------------------------------
# Factory: build env arrays from the panel DataFrame
# ---------------------------------------------------------------------------
def build_env_arrays(
    panel: pd.DataFrame,
    tickers: list[str],
    turbulence: pd.Series,
    turb_thresh: float,
) -> StockTradingEnv:
    """
    Converts the wide panel + turbulence Series into a StockTradingEnv.
    Indicator layout per row: [macd_t0, rsi_t0, cci_t0, adx_t0, macd_t1, ...]
    """
    price_array = panel["close"][tickers].values.astype(np.float32)
    turb_array  = turbulence.reindex(panel.index).fillna(0).values.astype(np.float32)

    ind_cols = []
    for tk in tickers:
        for field in ["macd", "rsi", "cci", "adx"]:
            ind_cols.append(panel[field][tk])
    indicator_df = pd.concat(ind_cols, axis=1).fillna(0).values.astype(np.float32)

    return StockTradingEnv(
        price_array       = price_array,
        indicator_array   = indicator_df,
        turbulence_array  = turb_array,
        turbulence_thresh = turb_thresh,
    )
