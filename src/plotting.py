"""Matplotlib chart helpers for the notebook. One consistent style throughout:
single blue for prevalence bars, blue/orange for two-group comparisons, grey reference line
for the overall prevalence so every chart can be read against the population baseline."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, TEXT2 = "#191919", "#666666"
SERIES = [BLUE, ORANGE, AQUA, "#f2a600"]


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbbbbb",
            "axes.labelcolor": TEXT2,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.grid.axis": "y",
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def prevalence_bars(ax, table: pd.DataFrame, title: str, baseline: float | None = None, color: str = BLUE):
    """Bar per group with 95% CI whiskers, value labels and an optional population baseline."""
    labels = [str(i) for i in table.index]
    x = np.arange(len(labels))
    rate = table["rate_%"].values
    err = [rate - table["ci_low_%"].values, table["ci_high_%"].values - rate]
    ax.bar(x, rate, color=color, width=0.62, edgecolor="white", linewidth=2)
    ax.errorbar(x, rate, yerr=err, fmt="none", ecolor="#444444", elinewidth=1, capsize=3)
    for xi, r, n in zip(x, rate, table["n"].values):
        ax.text(xi, 2, f"{r:.0f}%\nn={n}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
    if baseline is not None:
        ax.axhline(baseline, color=GREY, linestyle="--", linewidth=1)
        ax.text(-0.45, 95, f"- - all patients {baseline:.0f}%", ha="left", va="top", fontsize=8, color=TEXT2)
    ax.set_xticks(x, labels, rotation=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Hypertension prevalence (%)")
    ax.set_title(title, loc="left")
    return ax


def grouped_lines(ax, pivot: pd.DataFrame, title: str, ylabel: str = "Hypertension prevalence (%)"):
    """One line per column of a pivot table, direct-labelled at the right end."""
    x = np.arange(len(pivot.index))
    for i, col in enumerate(pivot.columns):
        c = SERIES[i % len(SERIES)]
        ax.plot(x, pivot[col].values, marker="o", markersize=6, linewidth=2, color=c, label=str(col))
        ax.text(x[-1] + 0.08, pivot[col].values[-1], str(col), color=TEXT, va="center", fontsize=9)
    ax.set_xticks(x, [str(i) for i in pivot.index])
    ax.set_xlim(-0.3, len(x) - 0.3 + 0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", fontsize=8)
    return ax


def forest_plot(ax, table: pd.DataFrame, title: str):
    """Odds ratios with 95% CI on a log axis; reference line at OR = 1 (no association)."""
    t = table.iloc[::-1]
    y = np.arange(len(t))
    sig = t["ci_low"].gt(1) | t["ci_high"].lt(1)
    colors = np.where(sig, BLUE, GREY)
    ax.hlines(y, t["ci_low"], t["ci_high"], color=colors, linewidth=2)
    ax.scatter(t["odds_ratio"], y, color=colors, s=36, zorder=3)
    ax.axvline(1, color=TEXT2, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_yticks(y, t.index)
    ax.set_xlabel("Adjusted odds ratio (log scale, 95% CI) - grey = CI crosses 1")
    ax.grid(axis="x", color="#e6e6e6")
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    return ax
