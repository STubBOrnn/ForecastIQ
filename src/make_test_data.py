"""
make_test_data.py - Create a SYNTHETIC practice file so you can test the
pipeline before you download the real data.

!!! The numbers produced here are NOT real IIP values. !!!
They are random numbers shaped like a monthly index (trend + yearly pattern
+ noise). The script also writes a flag file, and every later step reads
that flag and labels the JSON and the dashboard as "SYNTHETIC TEST DATA".
Delete data/raw/iip_raw.csv and the flag file before using real data.

The file is deliberately messy (extra spaces, mixed capitals, a duplicate
row, a missing value, a text value) so you can watch the cleaning step fix it.
"""
import numpy as np
import pandas as pd

from config import RAW_FILE, SECTOR_NAMES, SYNTHETIC_FLAG_FILE, RAW_DIR


def make_series(n_months, start_level, slope, season_amp, noise_sd, rng):
    """Return n_months values: level + trend + yearly wave + noise."""
    t = np.arange(n_months)                       # 0, 1, 2, ...
    # Months are counted from April, so t=0 is April. The yearly wave
    # peaks in March (t=11) to imitate a financial-year-end push.
    season = season_amp * np.cos(2 * np.pi * (t - 11) / 12)
    noise = rng.normal(0, noise_sd, n_months)
    return start_level + slope * t + season + noise


def main():
    rng = np.random.default_rng(seed=42)          # same numbers every run
    dates = pd.date_range("2023-04-01", "2026-10-01", freq="MS")
    rows = []
    for i, name in enumerate(SECTOR_NAMES):
        values = make_series(
            n_months=len(dates),
            start_level=100 + rng.uniform(-8, 8),
            slope=rng.uniform(-0.15, 0.6),
            season_amp=rng.uniform(2, 9),
            noise_sd=rng.uniform(0.8, 3.0),
            rng=rng,
        )
        for d, v in zip(dates, values):
            rows.append({"Month": d.strftime("%b-%Y"),   # e.g. "Apr-2023"
                         "Category": name,
                         "Index": round(float(v), 1)})

    df = pd.DataFrame(rows)

    # --- Inject realistic problems for the cleaning chapter ------------
    df.loc[0, "Category"] = "  mining & quarrying "        # bad spacing/case
    df.loc[5, "Index"] = np.nan                            # missing value
    df["Index"] = df["Index"].astype(object)
    df.loc[10, "Index"] = "NA"                             # text in a number column
    df = pd.concat([df, df.iloc[[20]]], ignore_index=True) # exact duplicate row

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_FILE, index=False)
    SYNTHETIC_FLAG_FILE.write_text("This raw file is synthetic test data.\n")
    print(f"Wrote {len(df)} SYNTHETIC rows to {RAW_FILE}")
    print("Remember: these are NOT real IIP numbers.")


if __name__ == "__main__":
    main()
