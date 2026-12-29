"""
features.py - Small helper functions shared by several scripts.
"""
import pandas as pd

from config import CLEAN_FILE


def load_clean():
    """Read the cleaned file and make sure 'date' is a real datetime."""
    df = pd.read_csv(CLEAN_FILE, parse_dates=["date"])
    return df.sort_values(["sector", "date"]).reset_index(drop=True)


def add_growth(df):
    """
    Add two growth-rate columns, computed separately inside each sector:
      mom_growth_pct : month-on-month  = (this month / last month - 1) * 100
      yoy_growth_pct : year-on-year    = (this month / same month last year - 1) * 100
    The first 1 (MoM) or 12 (YoY) months of each sector have no earlier
    value to compare with, so they are NaN. That is correct, not a bug.
    """
    df = df.sort_values(["sector", "date"]).copy()
    grouped = df.groupby("sector")["value"]
    df["mom_growth_pct"] = grouped.pct_change(1, fill_method=None) * 100
    df["yoy_growth_pct"] = grouped.pct_change(12, fill_method=None) * 100
    return df


def sector_frame(df, sector):
    """Return one sector in Prophet's format: columns ds (date) and y (value)."""
    one = df[df["sector"] == sector][["date", "value"]].dropna()
    return one.rename(columns={"date": "ds", "value": "y"}).reset_index(drop=True)
