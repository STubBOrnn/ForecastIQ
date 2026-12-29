"""
run_pipeline.py - Run every Python step in the correct order.

    python run_pipeline.py            # uses data/raw/iip_raw.csv
    python run_pipeline.py --skip-eda # faster: no charts
"""
import sys
import time

import preprocess
import eda
import forecast
import evaluate
import export_json

STEPS = [
    ("1/5 Clean and preprocess", preprocess.main),
    ("2/5 Exploratory analysis", eda.main),
    ("3/5 Train Prophet + forecast", forecast.main),
    ("4/5 Evaluate models", evaluate.main),
    ("5/5 Export JSON + insights", export_json.main),
]


def main():
    skip_eda = "--skip-eda" in sys.argv
    start = time.time()
    for title, step in STEPS:
        if skip_eda and step is eda.main:
            continue
        print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        step()
    print(f"\nPipeline finished in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
