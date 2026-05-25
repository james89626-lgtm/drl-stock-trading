"""
Visualisation for DRL ensemble results.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _save(fig, name: str, output_dir: str | None = None):
    d = output_dir or RESULTS_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Portfolio value over time
# ---------------------------------------------------------------------------
def plot_portfolio(
    dates,
    ensemble_pv:   np.ndarray,
    bnh_pv:        np.ndarray,
    agent_selections: list,
    output_dir:    str | None = None,
):
    fig, ax = plt.subplots(figsize=(14, 6))

    n = min(len(dates), len(ensemble_pv), len(bnh_pv))
    ax.plot(dates[:n], ensemble_pv[:n] / ensemble_pv[0],
            color="steelblue", lw=1.8, label="DRL Ensemble")
    ax.plot(dates[:n], bnh_pv[:n] / bnh_pv[0],
            color="grey", lw=1.2, ls="--", label="Buy & Hold")

    # Shade quarterly windows by active agent
    agent_colors = {"A2C": "#e05c5c", "PPO": "#5cb85c", "DDPG": "#f0ad4e"}
    for i, (q_start, agent_name) in enumerate(agent_selections):
        q_end = agent_selections[i + 1][0] if i + 1 < len(agent_selections) else dates[-1]
        ax.axvspan(q_start, q_end, alpha=0.10,
                   color=agent_colors.get(agent_name, "grey"))

    patches = [mpatches.Patch(color=c, alpha=0.4, label=n)
               for n, c in agent_colors.items()]
    legend1 = ax.legend(handles=patches, loc="upper left", fontsize=8, title="Active Agent")
    ax.add_artist(legend1)
    ax.legend(loc="lower right", fontsize=9)

    ax.set_xlabel("Date")
    ax.set_ylabel("Normalised Portfolio Value")
    ax.set_title("DRL Ensemble vs Buy-and-Hold (S&P 500 Top-30)")
    ax.grid(True, alpha=0.3)
    _save(fig, "portfolio_value.png", output_dir)


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------
def plot_drawdown(dates, portfolio_values: np.ndarray, output_dir: str | None = None):
    pv      = np.asarray(portfolio_values)
    running = np.maximum.accumulate(pv)
    dd      = (pv - running) / running * 100   # percent

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(dates[:len(dd)], dd, 0, color="firebrick", alpha=0.5)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Portfolio Drawdown")
    ax.grid(True, alpha=0.3)
    _save(fig, "drawdown.png", output_dir)


# ---------------------------------------------------------------------------
# Per-quarter agent selection
# ---------------------------------------------------------------------------
def plot_agent_selection(agent_selections: list, output_dir: str | None = None):
    if not agent_selections:
        return
    dates_sel = [pd.Timestamp(d) for d, _ in agent_selections]
    agents    = [a for _, a in agent_selections]
    agent_idx = {"A2C": 0, "PPO": 1, "DDPG": 2}
    colors    = {"A2C": "#e05c5c", "PPO": "#5cb85c", "DDPG": "#f0ad4e"}

    fig, ax = plt.subplots(figsize=(14, 3))
    for i, (dt, ag) in enumerate(zip(dates_sel, agents)):
        ax.bar(dt, 1, width=60, color=colors.get(ag, "grey"), align="edge")
        ax.text(dt, 0.5, ag, ha="left", va="center", fontsize=7, color="white", fontweight="bold")

    ax.set_yticks([])
    ax.set_xlabel("Date")
    ax.set_title("Active Agent per Quarter")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "agent_selection.png", output_dir)


# ---------------------------------------------------------------------------
# Quarterly Sharpe comparison heatmap
# ---------------------------------------------------------------------------
def plot_sharpe_history(
    per_agent_values: dict,
    output_dir: str | None = None,
):
    from evaluation import sharpe_ratio

    records = []
    for q_start, agent_pvs in per_agent_values.items():
        row = {"Quarter": q_start}
        for agent, pv in agent_pvs.items():
            row[agent] = sharpe_ratio(pv)
        records.append(row)

    if not records:
        return

    df = pd.DataFrame(records).set_index("Quarter")

    fig, ax = plt.subplots(figsize=(14, 4))
    width = 0.25
    x = np.arange(len(df))
    for i, col in enumerate(["A2C", "PPO", "DDPG"]):
        if col in df.columns:
            ax.bar(x + i * width, df[col], width, label=col)

    ax.set_xticks(x + width)
    ax.set_xticklabels(df.index, rotation=45, ha="right", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Per-Quarter Sharpe Ratio by Agent")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "quarterly_sharpe.png", output_dir)


# ---------------------------------------------------------------------------
# Summary table as PNG
# ---------------------------------------------------------------------------
def save_metrics_table(metrics: list[dict], output_dir: str | None = None):
    df = pd.DataFrame(metrics)
    d  = output_dir or RESULTS_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "metrics.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    fig, ax = plt.subplots(figsize=(10, len(df) * 0.55 + 1))
    ax.axis("off")
    tbl = ax.table(
        cellText  = df.values,
        colLabels = df.columns,
        cellLoc   = "center",
        loc       = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.4)
    ax.set_title("Performance Metrics", fontsize=12, pad=10)
    _save(fig, "metrics_table.png", output_dir)
