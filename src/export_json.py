"""
export_json.py - Combine history, forecasts, evaluation and insights into
one structured JSON file that the JavaScript dashboard reads.

Inputs : data/processed/iip_clean.csv, forecasts/forecasts.csv,
         forecasts/metrics.csv, forecasts/holdout_predictions.csv
Outputs: forecasts/forecastiq.json  (and a copy in dashboard/data/)
"""
import json
import math
import shutil
from datetime import datetime, timezone

import pandas as pd

from config import (SECTORS, FORECAST_CSV, METRICS_CSV, JSON_FILE, FORECAST_DIR,
                    DASHBOARD_DATA_DIR, DATA_SOURCE, DATA_SOURCE_URL, BASE_YEAR,
                    FORECAST_HORIZON, INTERVAL_WIDTH, PROPHET_PARAMS,
                    SYNTHETIC_FLAG_FILE)
from features import load_clean, add_growth
from insights import generate_insights

SCHEMA_VERSION = "1.0"


def clean_number(x, digits=2):
    """JSON has no NaN. Convert NaN/inf/None to None (-> null) and round."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, digits)


def iso(d):
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def build_sector(meta, hist, fc, holdout, metrics_row):
    h = hist.sort_values("date")
    f = fc.sort_values("ds")
    history = [{"date": iso(r.date), "value": clean_number(r.value),
                "yoy_growth_pct": clean_number(r.yoy_growth_pct),
                "mom_growth_pct": clean_number(r.mom_growth_pct),
                "imputed": bool(r.was_imputed)} for r in h.itertuples()]
    forecast = [{"date": iso(r.ds), "yhat": clean_number(r.yhat),
                 "yhat_lower": clean_number(r.yhat_lower),
                 "yhat_upper": clean_number(r.yhat_upper)} for r in f.itertuples()]
    backtest = [{"date": iso(r.ds), "actual": clean_number(r.y),
                 "predicted": clean_number(r.yhat), "lower": clean_number(r.yhat_lower),
                 "upper": clean_number(r.yhat_upper)} for r in holdout.itertuples()]

    # Summary numbers used by the dashboard cards and the insight rules
    last = h.dropna(subset=["value"]).iloc[-1]
    end = f.iloc[-1]
    year_before = h.loc[h["date"] == end["ds"] - pd.DateOffset(years=1), "value"]
    fc_yoy = (end["yhat"] / year_before.iloc[0] - 1) * 100 if len(year_before) else None
    width = ((f["yhat_upper"] - f["yhat_lower"]) / f["yhat"] * 100).mean()

    metrics = None
    if metrics_row is not None:
        m = metrics_row
        metrics = {
            "test_start": m["test_start"], "test_end": m["test_end"],
            "holdout_mae": clean_number(m["holdout_mae"]),
            "holdout_rmse": clean_number(m["holdout_rmse"]),
            "holdout_mape": clean_number(m["holdout_mape"]),
            "holdout_interval_coverage_pct": clean_number(m["holdout_coverage"], 1),
            "cv_mae": clean_number(m["cv_mae"]),
            "cv_mape": clean_number(m["cv_mape"]),
            "cv_folds": int(m["cv_folds"]),
            "cv_naive_mae": clean_number(m["cv_naive_mae"]),
            "cv_seasonal_naive_mae": clean_number(m["cv_snaive_mae"]),
            "best_baseline": m["best_baseline"],
            "best_baseline_mae": clean_number(m["best_baseline_mae"]),
            "beats_best_baseline": bool(m["beats_best_baseline"]),
        }

    inside = [b for b in backtest if None not in (b["actual"], b["lower"], b["upper"])]
    summary = {
        "name": meta["name"],
        "holdout_points": len(inside),
        "holdout_inside_interval": sum(b["lower"] <= b["actual"] <= b["upper"] for b in inside),
        "last_actual_date": iso(last["date"]),
        "last_actual_value": clean_number(last["value"]),
        "latest_label": pd.Timestamp(last["date"]).strftime("%b %Y"),
        "latest_yoy_pct": clean_number(last["yoy_growth_pct"]),
        "forecast_end_date": iso(end["ds"]),
        "forecast_end_label": pd.Timestamp(end["ds"]).strftime("%b %Y"),
        "forecast_end_value": clean_number(end["yhat"]),
        "forecast_change_pct": clean_number((end["yhat"] / last["value"] - 1) * 100),
        "forecast_yoy_pct": clean_number(fc_yoy),
        "mom_volatility_pct": clean_number(h["mom_growth_pct"].std()),
        "avg_interval_width_pct": clean_number(width),
        "beats_best_baseline": metrics["beats_best_baseline"] if metrics else None,
        "best_baseline": metrics["best_baseline"] if metrics else None,
        "holdout_mape": metrics["holdout_mape"] if metrics else None,
    }
    return {"id": meta["id"], "name": meta["name"], "group": meta["group"],
            "history": history, "forecast": forecast, "backtest": backtest,
            "metrics": metrics, "summary": summary}


def validate_payload(payload):
    """Basic structural checks before we write the file."""
    assert payload["sectors"], "no sectors"
    for s in payload["sectors"]:
        assert len(s["forecast"]) == FORECAST_HORIZON, f"{s['name']}: wrong horizon"
        assert s["history"], f"{s['name']}: empty history"
        assert s["forecast"][0]["date"] > s["history"][-1]["date"], "forecast overlaps history"
        for p in s["forecast"]:
            assert p["yhat_lower"] <= p["yhat"] <= p["yhat_upper"], f"{s['name']}: bad interval"
    # allow_nan=False raises an error if any NaN slipped through
    json.dumps(payload, allow_nan=False)


def main():
    hist = add_growth(load_clean())
    fc = pd.read_csv(FORECAST_CSV, parse_dates=["ds"])
    metrics = pd.read_csv(METRICS_CSV) if METRICS_CSV.exists() else pd.DataFrame()
    hold_path = FORECAST_DIR / "holdout_predictions.csv"
    holdout = (pd.read_csv(hold_path, parse_dates=["ds"]) if hold_path.exists()
               else pd.DataFrame(columns=["sector", "ds", "y", "yhat", "yhat_lower", "yhat_upper"]))

    sectors = []
    for meta in SECTORS:
        name = meta["name"]
        if name not in set(fc["sector"]):
            print(f"[skip] no forecast for {name}")
            continue
        mrow = metrics[metrics["sector"] == name].iloc[0] if len(metrics) and \
            (metrics["sector"] == name).any() else None
        sectors.append(build_sector(meta, hist[hist["sector"] == name],
                                    fc[fc["sector"] == name],
                                    holdout[holdout["sector"] == name], mrow))

    is_synthetic = SYNTHETIC_FLAG_FILE.exists()
    payload = {
        "metadata": {
            "project": "ForecastIQ",
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_synthetic": is_synthetic,
            "data_source": ("SYNTHETIC TEST DATA - NOT REAL IIP VALUES" if is_synthetic
                            else DATA_SOURCE),
            "data_source_url": None if is_synthetic else DATA_SOURCE_URL,
            "base_year": BASE_YEAR,
            "unit": "Index (base year = 100)",
            "frequency": "monthly",
            "last_actual_date": max(s["summary"]["last_actual_date"] for s in sectors),
            "forecast_horizon_months": FORECAST_HORIZON,
            "interval_width": INTERVAL_WIDTH,
            "model": {"name": "Prophet", "params": PROPHET_PARAMS},
            "insights_method": "rule-based (no large language model)",
        },
        "sectors": sectors,
        "insights": generate_insights([s["summary"] for s in sectors]),
    }
    validate_payload(payload)

    JSON_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(JSON_FILE, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(JSON_FILE, DASHBOARD_DATA_DIR / "forecastiq.json")
    size_kb = JSON_FILE.stat().st_size / 1024
    print(f"Wrote {JSON_FILE} ({size_kb:.0f} KB) with {len(sectors)} sectors "
          f"and {len(payload['insights'])} insights; copied to dashboard/data/")
    for ins in payload["insights"]:
        print(" -", ins["text"])


if __name__ == "__main__":
    main()
