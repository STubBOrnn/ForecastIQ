"""
eda.py - Exploratory Data Analysis of the 10 IIP series.

Writes charts to reports/figures/ and prints summary tables.
Nothing here is "the answer": the charts are questions you look at.
"""
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURE_DIR, SECTOR_NAMES
from features import load_clean, add_growth

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def summary_table(df):
    """One row per sector with basic descriptive statistics."""
    g = df.groupby("sector")
    table = pd.DataFrame({
        "first_month": g["date"].min().dt.strftime("%b %Y"),
        "last_month": g["date"].max().dt.strftime("%b %Y"),
        "months": g["value"].count(),
        "mean": g["value"].mean().round(1),
        "min": g["value"].min().round(1),
        "max": g["value"].max().round(1),
        "latest": g["value"].last().round(1),
        "latest_yoy_%": g["yoy_growth_pct"].last().round(1),
        "mom_volatility_%": g["mom_growth_pct"].std().round(2),
    })
    return table.sort_values("mom_volatility_%", ascending=False)


def plot_history(df):
    """Small multiples: one panel per sector, same x-axis."""
    fig, axes = plt.subplots(5, 2, figsize=(11, 13), sharex=True)
    for ax, sector in zip(axes.flat, SECTOR_NAMES):
        s = df[df["sector"] == sector]
        ax.plot(s["date"], s["value"], color="#2a6f97", lw=1.6)
        ax.axhline(100, color="grey", lw=0.8, ls="--")      # base-year level
        ax.set_title(sector, fontsize=10)
    fig.suptitle("IIP by series (index, base 2022-23 = 100)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_history_small_multiples.png")
    plt.close(fig)


def plot_monthly_pattern(df):
    """Average value of each calendar month relative to that sector's
    yearly average: a first, rough look at seasonality."""
    d = df.copy()
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["rel"] = d["value"] / d.groupby(["sector", "year"])["value"].transform("mean") * 100
    pattern = d.pivot_table(index="month", columns="sector", values="rel", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 5))
    for sector in pattern.columns:
        ax.plot(pattern.index, pattern[sector], marker="o", ms=3, lw=1, label=sector)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                        "Sep", "Oct", "Nov", "Dec"])
    ax.axhline(100, color="black", lw=0.8)
    ax.set_ylabel("% of that year's average")
    ax.set_title("Average monthly pattern (seasonality check)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "02_monthly_pattern.png")
    plt.close(fig)
    return pattern.round(1)


def plot_yoy_heatmap(df):
    """Year-on-year growth for every sector and month, as coloured cells."""
    pivot = df.pivot_table(index="sector", columns="date", values="yoy_growth_pct")
    pivot = pivot.dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    lim = np.nanpercentile(np.abs(pivot.values), 95)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    step = max(1, len(pivot.columns) // 12)
    ax.set_xticks(range(0, len(pivot.columns), step))
    ax.set_xticklabels([d.strftime("%b %y") for d in pivot.columns[::step]], fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="YoY growth %")
    ax.set_title("Year-on-year growth (blue = growth, red = contraction)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "03_yoy_heatmap.png")
    plt.close(fig)


def plot_volatility(table):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = table.sort_values("mom_volatility_%")
    ax.barh(t.index, t["mom_volatility_%"], color="#2a6f97")
    ax.set_xlabel("Standard deviation of month-on-month growth (%)")
    ax.set_title("Volatility by series")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_volatility.png")
    plt.close(fig)


def correlation(df):
    """Correlation of month-on-month growth between series. We use growth
    rates, not levels, because two series that both trend upward look
    'correlated' even if their monthly movements are unrelated."""
    wide = df.pivot_table(index="date", columns="sector", values="mom_growth_pct")
    corr = wide.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation of month-on-month growth")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_correlation.png")
    plt.close(fig)
    return corr.round(2)


def unusual_months(df, z_cut=2.5):
    """Flag months whose MoM growth is far from that sector's usual MoM growth.
    z = (value - mean) / std ; |z| > 2.5 is 'unusual' (a rule of thumb)."""
    d = df.dropna(subset=["mom_growth_pct"]).copy()
    stats = d.groupby("sector")["mom_growth_pct"].agg(["mean", "std"])
    d = d.join(stats, on="sector")
    d["z"] = (d["mom_growth_pct"] - d["mean"]) / d["std"]
    flagged = d[d["z"].abs() > z_cut]
    cols = ["sector", "date", "value", "mom_growth_pct", "z"]
    return flagged[cols].round({"value": 1, "mom_growth_pct": 2, "z": 2})


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = add_growth(load_clean())
    table = summary_table(df)
    print("\n=== Summary by sector ===")
    print(table.to_string())
    plot_history(df)
    pattern = plot_monthly_pattern(df)
    print("\n=== Monthly pattern (% of yearly average) ===")
    print(pattern.to_string())
    plot_yoy_heatmap(df)
    plot_volatility(table)
    corr = correlation(df)
    print("\n=== Most correlated pairs (MoM growth) ===")
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
                 .stack().sort_values(ascending=False))
    print(pairs.head(5).to_string())
    print("\n=== Unusual months (|z| > 2.5) ===")
    flagged = unusual_months(df)
    print(flagged.to_string(index=False) if len(flagged) else "none")
    print(f"\nCharts saved in {FIGURE_DIR}")


if __name__ == "__main__":
    main()
