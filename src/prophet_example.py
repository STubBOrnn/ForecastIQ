"""
prophet_example.py - Prophet on ONE series, step by step (Chapter 8).

Run:  python prophet_example.py
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from prophet import Prophet

from config import FIGURE_DIR
from features import load_clean, sector_frame

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

# 1-4. Load the clean data and prepare ds / y for one sector
df = load_clean()
history = sector_frame(df, "Manufacturing")
print(history.head(3))
print(history.dtypes)
print("months of history:", len(history))

# 5. Create the model (settings explained in Chapter 8)
model = Prophet(
    yearly_seasonality=5,         # yearly pattern, Fourier order 5
    weekly_seasonality=False,     # monthly data: no weekly pattern
    daily_seasonality=False,      # ...and no daily pattern
    seasonality_mode="additive",
    changepoint_prior_scale=0.05,
    interval_width=0.80,          # 80% prediction interval
)

# 6. Fit (learn the parameters from history)
model.fit(history)

# 7. Future dates: the 4 months after the last observed month
future = model.make_future_dataframe(periods=4, freq="MS")
print(future.tail(5))

# 8. Predict for every row of `future` (history + 4 new months)
np.random.seed(42)                # repeatable uncertainty intervals
forecast = model.predict(future)

# 9. Extract the 4 forecast months and the columns we need
last_date = history["ds"].max()
next4 = forecast[forecast["ds"] > last_date][["ds", "yhat", "yhat_lower", "yhat_upper"]]
print(next4.set_index("ds").round(2))

# Components of the first forecast month
cols = ["ds", "trend", "yearly", "yhat"]
print(forecast.loc[forecast["ds"] > last_date, cols].head(1).set_index("ds").round(2))

# 10. Visualise
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
fig = model.plot(forecast)
fig.savefig(FIGURE_DIR / "08_single_series_forecast.png")
fig = model.plot_components(forecast)
fig.savefig(FIGURE_DIR / "09_single_series_components.png")
plt.close("all")

# 11. Interpret the interval width
width = (next4["yhat_upper"] - next4["yhat_lower"]).round(2).tolist()
print("interval widths (index points):", width)
