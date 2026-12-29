"""
forecast_simple.py - The BEGINNER version of forecast.py.

Same result, written as one straight script with a comment on every step
and no helper functions. Read this first, then compare it with forecast.py.
"""
import logging

import numpy as np
import pandas as pd
from prophet import Prophet

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)   # hide optimiser chatter

# Read the cleaned table (columns: date, sector, value, was_imputed)
df = pd.read_csv("../data/processed/iip_clean.csv", parse_dates=["date"])

all_forecasts = []                       # we will collect one small table per sector

# Loop over every sector name that appears in the data
for sector in sorted(df["sector"].unique()):

    # 1. Keep only this sector's rows, drop missing values, sort by date
    one = df[df["sector"] == sector].dropna(subset=["value"]).sort_values("date")

    # 2. Prophet needs two columns called ds (date) and y (value)
    history = one.rename(columns={"date": "ds", "value": "y"})[["ds", "y"]]

    # 3. Skip sectors with too little data to learn a yearly pattern
    if len(history) < 24:
        print(f"Skipping {sector}: only {len(history)} months")
        continue

    # 4. Create a NEW model for this sector (a Prophet object can be fitted once)
    model = Prophet(yearly_seasonality=5, weekly_seasonality=False,
                    daily_seasonality=False, interval_width=0.80)

    # 5. Learn trend + yearly seasonality from this sector's history
    model.fit(history)

    # 6. Make a table of dates: all history months + the next 4 month-starts
    future = model.make_future_dataframe(periods=4, freq="MS")

    # 7. Predict every date in that table (same seed -> same intervals each run)
    np.random.seed(42)
    forecast = model.predict(future)

    # 8. Keep only the 4 months AFTER the last real month
    last_month = history["ds"].max()
    next4 = forecast[forecast["ds"] > last_month][["ds", "yhat", "yhat_lower", "yhat_upper"]]

    # 9. Label the rows with the sector name and store them
    next4.insert(0, "sector", sector)
    all_forecasts.append(next4)
    print(f"{sector}: forecast {next4['ds'].min():%b %Y} to {next4['ds'].max():%b %Y}")

# 10. Stack the 10 small tables into one and save it
result = pd.concat(all_forecasts, ignore_index=True)
result.to_csv("../forecasts/forecasts_simple.csv", index=False)
print(result.head(8))
