"""
forecast.py - Train one Prophet model per sector and forecast 4 months ahead.

Output: forecasts/forecasts.csv with columns
        sector, ds, yhat, yhat_lower, yhat_upper
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet

from config import (FORECAST_HORIZON, FREQ, PROPHET_PARAMS, FORECAST_CSV,
                    FIGURE_DIR, SECTOR_NAMES, MIN_MONTHS_REQUIRED, RANDOM_SEED)
from features import load_clean, sector_frame

# Prophet prints a lot of technical messages from its optimiser (Stan).
# We only want to see warnings and errors.
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def build_model():
    """Create a fresh, untrained Prophet model with our settings."""
    return Prophet(**PROPHET_PARAMS)


def fit_and_forecast(history, horizon=FORECAST_HORIZON):
    """
    history : DataFrame with columns ds (month-start dates) and y (values)
    horizon : how many months to forecast after the last date in history
    returns : (model, forecast) where forecast has one row per month,
              history months first, then the `horizon` future months
    """
    if len(history) < MIN_MONTHS_REQUIRED:
        raise ValueError(f"only {len(history)} months; need {MIN_MONTHS_REQUIRED}")
    if history["ds"].duplicated().any():
        raise ValueError("duplicate dates in history")
    model = build_model()
    model.fit(history)                                   # learn trend + seasonality
    future = model.make_future_dataframe(periods=horizon, freq=FREQ)
    # Prophet builds intervals by random simulation; fixing the seed makes
    # yhat_lower / yhat_upper identical every time you run the pipeline.
    np.random.seed(RANDOM_SEED)
    forecast = model.predict(future)                     # yhat, yhat_lower, yhat_upper ...
    return model, forecast


def check_future_dates(history, future_part, horizon=FORECAST_HORIZON):
    """The forecast must be exactly the next `horizon` months, no gaps."""
    expected = pd.date_range(history["ds"].max(), periods=horizon + 1, freq=FREQ)[1:]
    actual = pd.DatetimeIndex(future_part["ds"])
    if not actual.equals(expected):
        raise ValueError(f"forecast dates {list(actual)} != expected {list(expected)}")


def forecast_all(df):
    results, failures = [], {}
    for sector in SECTOR_NAMES:
        history = sector_frame(df, sector)
        try:
            model, fc = fit_and_forecast(history)
            future_part = fc[fc["ds"] > history["ds"].max()]
            check_future_dates(history, future_part)
            out = future_part[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
            out.insert(0, "sector", sector)
            results.append(out)
            first, last = out.iloc[0], out.iloc[-1]
            print(f"[ok] {sector:45s} {first['ds']:%b %Y} -> {last['ds']:%b %Y}  "
                  f"yhat {first['yhat']:.1f} ... {last['yhat']:.1f}")
            if sector == SECTOR_NAMES[1]:          # save example plots for one sector
                save_example_plots(model, fc, sector)
        except Exception as err:                    # keep going if one sector fails
            failures[sector] = str(err)
            print(f"[FAILED] {sector}: {err}")
    if not results:
        raise RuntimeError("every sector failed - check the cleaned data")
    return pd.concat(results, ignore_index=True), failures


def save_example_plots(model, fc, sector):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig = model.plot(fc, xlabel="Month", ylabel="Index")
    fig.suptitle(f"Prophet fit and 4-month forecast: {sector}")
    fig.savefig(FIGURE_DIR / "06_prophet_forecast_example.png")
    plt.close(fig)
    fig = model.plot_components(fc)
    fig.savefig(FIGURE_DIR / "07_prophet_components_example.png")
    plt.close(fig)


def main():
    df = load_clean()
    forecasts, failures = forecast_all(df)
    FORECAST_CSV.parent.mkdir(parents=True, exist_ok=True)
    forecasts = forecasts.round({"yhat": 2, "yhat_lower": 2, "yhat_upper": 2})
    forecasts.to_csv(FORECAST_CSV, index=False, date_format="%Y-%m-%d")
    print(f"\nSaved {len(forecasts)} forecast rows for "
          f"{forecasts['sector'].nunique()} sectors -> {FORECAST_CSV}")
    if failures:
        print("Failures:", failures)


if __name__ == "__main__":
    main()
