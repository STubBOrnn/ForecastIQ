"""
config.py - One place for every setting used by the ForecastIQ pipeline.

Every other script imports from here, so if you change a file name, a
sector name or a model setting, you change it once in this file.
"""
from pathlib import Path

# ---------------------------------------------------------------------
# 1. Folder locations (built relative to this file, so the project works
#    no matter which folder you run it from)
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FORECAST_DIR = PROJECT_ROOT / "forecasts"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
DASHBOARD_DATA_DIR = PROJECT_ROOT / "dashboard" / "data"

# The raw file you downloaded from MoSPI (eSankhyiki). Change the name to
# match your download. CSV (.csv) and Excel (.xlsx) both work.
RAW_FILE = RAW_DIR / "iip_raw.csv"

# Files the pipeline writes
CLEAN_FILE = PROCESSED_DIR / "iip_clean.csv"          # tidy long table
FORECAST_CSV = FORECAST_DIR / "forecasts.csv"          # all forecasts
METRICS_CSV = FORECAST_DIR / "metrics.csv"             # evaluation scores
JSON_FILE = FORECAST_DIR / "forecastiq.json"           # dashboard input

# ---------------------------------------------------------------------
# 2. Column mapping
#    Downloads rarely use the column names our code expects. Map YOUR
#    column names (left) to OUR standard names (right). Inspect your
#    file first (Chapter 3) and edit the left-hand side.
#    Standard names: "date", "sector", "value"
# ---------------------------------------------------------------------
COLUMN_MAP = {
    "Date": "date",
    "date": "date",
    "Month": "date",
    "Category": "sector",
    "Sector": "sector",
    "Index": "value",
    "Index Value": "value",
    "value": "value",
}

# ---------------------------------------------------------------------
# 3. The 10 series ForecastIQ models (IIP base 2022-23 = 100)
#    4 sectoral indices + 6 use-based indices, exactly as MoSPI publishes
#    them. "aliases" lists other spellings that we convert to the
#    canonical name during cleaning.
# ---------------------------------------------------------------------
SECTORS = [
    {"id": "mining", "name": "Mining and Quarrying", "group": "Sectoral",
     "aliases": ["mining", "mining & quarrying", "mining and quarrying"]},
    {"id": "manufacturing", "name": "Manufacturing", "group": "Sectoral",
     "aliases": ["manufacturing"]},
    {"id": "electricity_gas", "name": "Electricity and Gas Supply", "group": "Sectoral",
     "aliases": ["electricity & gas supply", "electricity and gas supply",
                 "electricity, gas supply"]},
    {"id": "water_waste", "name": "Water Supply, Sewerage and Waste Management",
     "group": "Sectoral",
     "aliases": ["water supply, sewerage and waste management",
                 "water supply, sewerage & waste management",
                 "water supply sewerage and waste management"]},
    {"id": "primary_goods", "name": "Primary Goods", "group": "Use-based",
     "aliases": ["primary goods"]},
    {"id": "capital_goods", "name": "Capital Goods", "group": "Use-based",
     "aliases": ["capital goods"]},
    {"id": "intermediate_goods", "name": "Intermediate Goods", "group": "Use-based",
     "aliases": ["intermediate goods"]},
    {"id": "infra_construction", "name": "Infrastructure and Construction Goods",
     "group": "Use-based",
     "aliases": ["infrastructure/construction goods",
                 "infrastructure and construction goods",
                 "infrastructure/ construction goods",
                 "infrastructure & construction goods"]},
    {"id": "consumer_durables", "name": "Consumer Durables", "group": "Use-based",
     "aliases": ["consumer durables"]},
    {"id": "consumer_non_durables", "name": "Consumer Non-Durables", "group": "Use-based",
     "aliases": ["consumer non-durables", "consumer non durables",
                 "consumer nondurables"]},
]
SECTOR_NAMES = [s["name"] for s in SECTORS]

# ---------------------------------------------------------------------
# 4. Forecasting settings
# ---------------------------------------------------------------------
FORECAST_HORIZON = 4          # months to forecast beyond the last actual month
TEST_MONTHS = 4               # months held back for the hold-out test
BACKTEST_ORIGINS = 3          # rolling-origin backtest: number of cut-off points
INTERVAL_WIDTH = 0.80         # 80% prediction interval (Prophet's default)
FREQ = "MS"                   # "Month Start": every date is the 1st of a month

PROPHET_PARAMS = {
    "growth": "linear",
    "yearly_seasonality": 5,          # Fourier order (see Chapter 8)
    "weekly_seasonality": False,      # monthly data has no weeks
    "daily_seasonality": False,       # ...and no days
    "seasonality_mode": "additive",
    "changepoint_prior_scale": 0.05,  # Prophet's default trend flexibility
    "interval_width": INTERVAL_WIDTH,
}

MIN_MONTHS_REQUIRED = 24      # refuse to model a series shorter than 2 years
RANDOM_SEED = 42              # makes Prophet's simulated intervals repeatable

# ---------------------------------------------------------------------
# 5. Metadata written into the JSON file (shown on the dashboard)
# ---------------------------------------------------------------------
DATA_SOURCE = ("National Statistics Office (NSO), Ministry of Statistics and "
               "Programme Implementation (MoSPI), Government of India - "
               "eSankhyiki portal, IIP base 2022-23")
DATA_SOURCE_URL = "https://esankhyiki.mospi.gov.in/macroindicators?product=iip"
BASE_YEAR = "2022-23 = 100"

# Set automatically to True by make_test_data.py. Never set it by hand.
SYNTHETIC_FLAG_FILE = RAW_DIR / "SYNTHETIC_TEST_DATA.flag"
