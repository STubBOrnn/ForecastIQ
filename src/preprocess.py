"""
preprocess.py - Turn the raw IIP download into a clean, tidy table.

Input : data/raw/iip_raw.csv (or .xlsx)  - whatever MoSPI gave you
Output: data/processed/iip_clean.csv     - columns: date, sector, value

Every step prints what it did, so you can see the data change.
"""
import sys

import numpy as np
import pandas as pd

from config import (RAW_FILE, CLEAN_FILE, COLUMN_MAP, SECTORS, SECTOR_NAMES,
                    FREQ, MIN_MONTHS_REQUIRED)

MONTH_NAMES = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}


# ---------------------------------------------------------------------
# Step 1: load
# ---------------------------------------------------------------------
def load_raw(path):
    """Read a CSV or Excel file into a DataFrame."""
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Download the data first (Chapter 3).")
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    print(f"[load] {len(df)} rows x {df.shape[1]} columns from {path.name}")
    return df


# ---------------------------------------------------------------------
# Step 2: financial-year layout -> one date column (only if needed)
# ---------------------------------------------------------------------
def combine_fy_and_month(df):
    """
    Some downloads have Year = '2023-24' (Indian financial year, April to
    March) and Month = 'April'. Turn that pair into a real calendar date.
    April-December belong to the first year (2023); January-March to the
    second (2024).
    """
    if not {"Year", "Month"}.issubset(df.columns):
        return df
    if not df["Year"].astype(str).str.match(r"^\d{4}-\d{2}$").all():
        return df
    start_year = df["Year"].astype(str).str[:4].astype(int)
    month_num = df["Month"].astype(str).str.strip().str.lower().map(MONTH_NAMES)
    if month_num.isna().any():
        bad = df.loc[month_num.isna(), "Month"].unique()[:5]
        sys.exit(f"ERROR: unknown month names {bad}")
    cal_year = np.where(month_num >= 4, start_year, start_year + 1)
    df = df.copy()
    df["date"] = pd.to_datetime({"year": cal_year, "month": month_num, "day": 1})
    df = df.drop(columns=["Year", "Month"])
    print("[fy] combined financial-year + month columns into 'date'")
    return df


# ---------------------------------------------------------------------
# Step 3: rename columns to our standard names
# ---------------------------------------------------------------------
def standardise_columns(df):
    df = df.rename(columns={c: COLUMN_MAP[c] for c in df.columns if c in COLUMN_MAP})
    # Wide layout? (one column per sector) -> melt into long layout
    if "sector" not in df.columns and "date" in df.columns:
        sector_cols = [c for c in df.columns if c != "date"]
        df = df.melt(id_vars="date", value_vars=sector_cols,
                     var_name="sector", value_name="value")
        print(f"[reshape] wide -> long using {len(sector_cols)} sector columns")
    missing = {"date", "sector", "value"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: columns {missing} not found. Edit COLUMN_MAP in config.py. "
                 f"Your columns are: {list(df.columns)}")
    print(f"[rename] columns are now {list(df[['date', 'sector', 'value']].columns)}")
    return df[["date", "sector", "value"]]


# ---------------------------------------------------------------------
# Step 4: dates
# ---------------------------------------------------------------------
def parse_dates(df):
    """Convert text such as 'Apr-2023', '2023-04' or '2023-04-01' to datetimes
    and move every date to the first day of its month."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        text = df["date"].astype(str).str.strip()
        parsed = None
        for fmt in ("%b-%Y", "%b %Y", "%B-%Y", "%B %Y", "%Y-%m", "%Y-%m-%d", "%d-%m-%Y"):
            attempt = pd.to_datetime(text, format=fmt, errors="coerce")
            if attempt.notna().all():
                parsed = attempt
                print(f"[dates] parsed with format {fmt}")
                break
        if parsed is None:
            sys.exit("ERROR: could not parse dates. Look at df['date'].head() "
                     "and add the right format to parse_dates().")
        df["date"] = parsed
    df["date"] = df["date"].dt.to_period("M").dt.to_timestamp()   # 1st of month
    return df


# ---------------------------------------------------------------------
# Step 5: sector names
# ---------------------------------------------------------------------
def clean_sector_names(df):
    """Trim spaces, lower-case, and map every known spelling to one name."""
    alias_to_name = {}
    for s in SECTORS:
        alias_to_name[s["name"].lower()] = s["name"]
        for a in s["aliases"]:
            alias_to_name[a.lower()] = s["name"]
    key = df["sector"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    df = df.copy()
    df["sector"] = key.map(alias_to_name)
    unknown = sorted(key[df["sector"].isna()].unique())
    if unknown:
        print(f"[sectors] ignoring {len(unknown)} series not in our 10: {unknown[:8]}")
    df = df.dropna(subset=["sector"])
    print(f"[sectors] {df['sector'].nunique()} of {len(SECTOR_NAMES)} expected sectors found")
    return df


# ---------------------------------------------------------------------
# Step 6: values
# ---------------------------------------------------------------------
def clean_values(df):
    """Force numbers; anything that is not a number becomes NaN."""
    df = df.copy()
    before = df["value"].isna().sum()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    after = df["value"].isna().sum()
    print(f"[values] {after - before} text values turned into NaN; {after} NaN in total")
    invalid = df["value"] <= 0          # an index of production cannot be <= 0
    if invalid.any():
        print(f"[values] {invalid.sum()} non-positive values set to NaN")
        df.loc[invalid, "value"] = np.nan
    return df


# ---------------------------------------------------------------------
# Step 7: duplicates
# ---------------------------------------------------------------------
def remove_duplicates(df):
    n0 = len(df)
    df = df.drop_duplicates()                       # identical rows
    print(f"[dupes] removed {n0 - len(df)} identical rows")
    clash = df.duplicated(subset=["sector", "date"], keep=False)
    if clash.any():
        # Same sector + month but different numbers: usually a revised
        # figure. We keep the LAST row (latest revision) and report it.
        print(f"[dupes] {clash.sum()} rows share a sector+month with different values:")
        print(df[clash].sort_values(["sector", "date"]).head(10).to_string(index=False))
        df = df.drop_duplicates(subset=["sector", "date"], keep="last")
    return df


# ---------------------------------------------------------------------
# Step 8: complete monthly calendar + careful gap filling
# ---------------------------------------------------------------------
def complete_and_fill(df):
    """Make sure every sector has every month, then fill only SHORT gaps."""
    pieces = []
    for sector, g in df.groupby("sector"):
        g = g.sort_values("date").set_index("date")
        full = pd.date_range(g.index.min(), g.index.max(), freq=FREQ)
        g = g.reindex(full)                     # missing months appear as NaN rows
        g["sector"] = sector
        n_missing = int(g["value"].isna().sum())
        # Fill ONLY isolated single-month gaps (a real value on both sides),
        # using the average of the two neighbours (linear interpolation).
        # Longer gaps stay NaN on purpose: inventing several months in a
        # row would be guessing, and Prophet can simply skip missing months.
        gap = g["value"].isna()
        isolated = gap & g["value"].shift(1).notna() & g["value"].shift(-1).notna()
        filled = g["value"].interpolate(method="linear", limit_area="inside")
        g.loc[isolated, "value"] = filled[isolated]
        still = int(g["value"].isna().sum())
        if n_missing:
            print(f"[gaps] {sector}: {n_missing} missing month(s), "
                  f"{n_missing - still} filled, {still} left as NaN")
        g.index.name = "date"
        pieces.append(g.reset_index())
    out = pd.concat(pieces, ignore_index=True)
    return out


def mark_imputed(clean, before):
    """Add a column saying which values were filled in by interpolation."""
    key = ["sector", "date"]
    merged = clean.merge(before[key + ["value"]].rename(columns={"value": "orig"}),
                         on=key, how="left")
    merged["was_imputed"] = merged["orig"].isna() & merged["value"].notna()
    return merged.drop(columns="orig")


# ---------------------------------------------------------------------
# Step 9: validation
# ---------------------------------------------------------------------
def validate(df):
    problems = []
    for sector, g in df.groupby("sector"):
        gaps = g["date"].diff().dropna().dt.days
        if (gaps > 31).any():
            problems.append(f"{sector}: months are not consecutive")
        if g["value"].isna().any():
            problems.append(f"{sector}: {g['value'].isna().sum()} unfilled NaN values")
        if g["value"].notna().sum() < MIN_MONTHS_REQUIRED:
            problems.append(f"{sector}: only {g['value'].notna().sum()} months of data")
    missing_sectors = set(SECTOR_NAMES) - set(df["sector"])
    if missing_sectors:
        problems.append(f"sectors not found: {sorted(missing_sectors)}")
    if problems:
        print("[validate] WARNINGS:")
        for p in problems:
            print("   -", p)
    else:
        print("[validate] all checks passed")
    return problems


def main():
    raw = load_raw(RAW_FILE)
    df = combine_fy_and_month(raw)
    df = standardise_columns(df)
    df = parse_dates(df)
    df = clean_sector_names(df)
    df = clean_values(df)
    df = remove_duplicates(df)
    df = df.sort_values(["sector", "date"]).reset_index(drop=True)
    before_fill = df.copy()
    df = complete_and_fill(df)
    df = mark_imputed(df, before_fill)
    df = df.sort_values(["sector", "date"]).reset_index(drop=True)
    validate(df)

    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False, date_format="%Y-%m-%d")
    print(f"[save] {len(df)} rows -> {CLEAN_FILE}")
    print(df.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
