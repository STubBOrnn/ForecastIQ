"""
evaluate.py - Measure how good the forecasts are BEFORE trusting them.

Two tests, both respecting time order (never train on the future):
  1. Hold-out test : hide the last TEST_MONTHS months, train on the rest,
                     forecast the hidden months, compare.
  2. Rolling-origin backtest : repeat the hold-out at BACKTEST_ORIGINS
                     different cut-off points and average the errors.
Every Prophet score is compared with two simple baselines:
  - naive          : "next months = last known month"
  - seasonal naive : "next months = same months last year"
If Prophet cannot beat the better of the two, it is not adding value
for that sector, and the dashboard says so.

Outputs: forecasts/metrics.csv and forecasts/holdout_predictions.csv
"""
import logging

import numpy as np
import pandas as pd

from config import (TEST_MONTHS, BACKTEST_ORIGINS, METRICS_CSV, FORECAST_DIR,
                    SECTOR_NAMES, FREQ)
from features import load_clean, sector_frame
from forecast import fit_and_forecast

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
HOLDOUT_CSV = FORECAST_DIR / "holdout_predictions.csv"


# ---------------- error metrics (actual = a, predicted = p) -------------
def mae(a, p):
    return float(np.mean(np.abs(a - p)))


def rmse(a, p):
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(a, p):
    """Mean Absolute Percentage Error. Undefined if any actual is 0."""
    a, p = np.asarray(a, float), np.asarray(p, float)
    if np.any(a == 0):
        return float("nan")
    return float(np.mean(np.abs((a - p) / a)) * 100)


def coverage(a, lower, upper):
    """Share of actual values that fell inside the prediction interval."""
    a = np.asarray(a)
    return float(np.mean((a >= lower) & (a <= upper)) * 100)


# ---------------- baselines --------------------------------------------
def naive_forecast(train, horizon):
    return np.repeat(train["y"].iloc[-1], horizon)


def seasonal_naive_forecast(train, horizon):
    """Value from 12 months before each target month."""
    last12 = train["y"].iloc[-12:].to_numpy()
    return np.array([last12[i % 12] for i in range(horizon)])


# ---------------- one train/test split ---------------------------------
def split_at(history, cutoff_index, horizon):
    """Train = rows before cutoff_index; test = the next `horizon` rows."""
    train = history.iloc[:cutoff_index]
    test = history.iloc[cutoff_index:cutoff_index + horizon]
    return train, test


def evaluate_split(train, test):
    horizon = len(test)
    _, fc = fit_and_forecast(train, horizon=horizon)
    pred = fc[fc["ds"].isin(test["ds"])].set_index("ds").loc[test["ds"]]
    a = test["y"].to_numpy()
    p = pred["yhat"].to_numpy()
    return {
        "mae": mae(a, p), "rmse": rmse(a, p), "mape": mape(a, p),
        "coverage": coverage(a, pred["yhat_lower"].to_numpy(), pred["yhat_upper"].to_numpy()),
        "naive_mae": mae(a, naive_forecast(train, horizon)),
        "snaive_mae": mae(a, seasonal_naive_forecast(train, horizon)),
    }, pred.reset_index()


def evaluate_sector(history):
    n = len(history)
    # 1. Hold-out: the most recent TEST_MONTHS months
    train, test = split_at(history, n - TEST_MONTHS, TEST_MONTHS)
    holdout, pred = evaluate_split(train, test)
    pred = pred[["ds", "yhat", "yhat_lower", "yhat_upper"]].merge(test, on="ds")

    # 2. Rolling origin: cut-offs step back TEST_MONTHS each time
    folds = []
    for k in range(BACKTEST_ORIGINS):
        cut = n - TEST_MONTHS * (k + 1)
        tr, te = split_at(history, cut, TEST_MONTHS)
        if len(tr) < 24:
            break
        scores, _ = evaluate_split(tr, te)
        folds.append(scores)
    cv = pd.DataFrame(folds).mean()

    row = {f"holdout_{k}": v for k, v in holdout.items()}
    row.update({f"cv_{k}": v for k, v in cv.items()})
    row["cv_folds"] = len(folds)
    row["test_start"] = test["ds"].min().strftime("%Y-%m-%d")
    row["test_end"] = test["ds"].max().strftime("%Y-%m-%d")
    # Compare Prophet with the BETTER of the two baselines for this sector
    baselines = {"naive": row["cv_naive_mae"], "seasonal naive": row["cv_snaive_mae"]}
    row["best_baseline"] = min(baselines, key=baselines.get)
    row["best_baseline_mae"] = baselines[row["best_baseline"]]
    row["beats_best_baseline"] = bool(row["cv_mae"] < row["best_baseline_mae"])
    return row, pred


def main():
    df = load_clean()
    rows, preds = [], []
    for sector in SECTOR_NAMES:
        history = sector_frame(df, sector)
        try:
            row, pred = evaluate_sector(history)
        except Exception as err:
            print(f"[FAILED] {sector}: {err}")
            continue
        row = {"sector": sector, **row}
        rows.append(row)
        pred.insert(0, "sector", sector)
        preds.append(pred)
        print(f"{sector:45s} holdout MAPE {row['holdout_mape']:5.2f}%  "
              f"CV MAE {row['cv_mae']:5.2f} vs best baseline ({row['best_baseline']}) "
              f"{row['best_baseline_mae']:5.2f}  "
              f"{'BEATS' if row['beats_best_baseline'] else 'does NOT beat'} it")
    metrics = pd.DataFrame(rows)
    num = metrics.select_dtypes("number").columns
    metrics[num] = metrics[num].round(3)
    metrics.to_csv(METRICS_CSV, index=False)
    holdout = pd.concat(preds, ignore_index=True)
    holdout.round({"yhat": 2, "yhat_lower": 2, "yhat_upper": 2}).to_csv(
        HOLDOUT_CSV, index=False, date_format="%Y-%m-%d")
    print(f"\nSaved metrics -> {METRICS_CSV}")
    print(f"Mean hold-out MAPE across sectors: {metrics['holdout_mape'].mean():.2f}%")
    print(f"Sectors where Prophet beats the best baseline (CV MAE): "
          f"{metrics['beats_best_baseline'].sum()} of {len(metrics)}")


if __name__ == "__main__":
    main()
