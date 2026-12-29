"""
insights.py - Rule-based, explainable "insights" written from the numbers.

IMPORTANT: this is NOT a large language model (LLM) and NOT generative AI.
Each sentence comes from a fixed rule applied to computed statistics, and
every insight carries the evidence numbers it was built from, so anyone
can check it. Same data in -> same sentences out.
"""

from config import INTERVAL_WIDTH as INTERVAL_NOMINAL

DECLINE_THRESHOLD = -1.0     # forecast YoY below -1% counts as "declining"


def fmt(x, unit="%"):
    sign = "+" if x > 0 else ""
    return f"{sign}{x:.1f}{unit}"


def generate_insights(summaries):
    """
    summaries: list of dicts, one per sector, with keys
      name, forecast_yoy_pct, forecast_end_label, latest_yoy_pct,
      latest_label, mom_volatility_pct, avg_interval_width_pct,
      beats_best_baseline, best_baseline, holdout_mape,
      holdout_points, holdout_inside_interval
    returns: list of insight dicts {type, sector, text, evidence}
    """
    out = []
    usable = [s for s in summaries if s.get("forecast_yoy_pct") is not None]

    if usable:
        # 1. Strongest forecast growth (year-on-year at the last forecast month)
        top = max(usable, key=lambda s: s["forecast_yoy_pct"])
        out.append({
            "type": "strongest_growth", "sector": top["name"],
            "text": (f"{top['name']} has the strongest forecast growth: the model's "
                     f"central forecast for {top['forecast_end_label']} is "
                     f"{fmt(top['forecast_yoy_pct'])} versus the same month a year earlier."),
            "evidence": {"forecast_yoy_pct": top["forecast_yoy_pct"]}})

        # 2. Declining sectors
        falling = sorted([s for s in usable if s["forecast_yoy_pct"] < DECLINE_THRESHOLD],
                         key=lambda s: s["forecast_yoy_pct"])
        if falling:
            names = ", ".join(f"{s['name']} ({fmt(s['forecast_yoy_pct'])})" for s in falling)
            text = (f"{len(falling)} series are forecast to be below their level of a year "
                    f"earlier by {falling[0]['forecast_end_label']}: {names}.")
        else:
            text = (f"No series is forecast to fall more than {abs(DECLINE_THRESHOLD):.0f}% "
                    f"year-on-year by the end of the forecast window.")
        out.append({"type": "declining", "sector": falling[0]["name"] if falling else None,
                    "text": text,
                    "evidence": {s["name"]: s["forecast_yoy_pct"] for s in falling}})

        # 3. Breadth: how many series are expected to grow
        growing = [s for s in usable if s["forecast_yoy_pct"] > 0]
        out.append({
            "type": "breadth", "sector": None,
            "text": (f"{len(growing)} of {len(usable)} series have a positive year-on-year "
                     f"central forecast for {usable[0]['forecast_end_label']}."),
            "evidence": {"growing": len(growing), "total": len(usable)}})

    # 4. Most volatile history
    vol = [s for s in summaries if s.get("mom_volatility_pct") is not None]
    if vol:
        v = max(vol, key=lambda s: s["mom_volatility_pct"])
        calm = min(vol, key=lambda s: s["mom_volatility_pct"])
        out.append({
            "type": "volatility", "sector": v["name"],
            "text": (f"{v['name']} has been the most volatile series: its month-on-month "
                     f"growth has a standard deviation of {v['mom_volatility_pct']:.1f} "
                     f"percentage points, against {calm['mom_volatility_pct']:.1f} for "
                     f"{calm['name']}, the steadiest."),
            "evidence": {"most": v["mom_volatility_pct"], "least": calm["mom_volatility_pct"]}})

    # 5. Forecast uncertainty
    unc = [s for s in summaries if s.get("avg_interval_width_pct") is not None]
    if unc:
        u = max(unc, key=lambda s: s["avg_interval_width_pct"])
        out.append({
            "type": "uncertainty", "sector": u["name"],
            "text": (f"{u['name']} carries the most forecast uncertainty: its 80% "
                     f"prediction interval is on average {u['avg_interval_width_pct']:.1f}% "
                     f"of the forecast value wide."),
            "evidence": {"avg_interval_width_pct": u["avg_interval_width_pct"]}})

    # 6. Latest actual year-on-year growth leaders and laggards
    latest = [s for s in summaries if s.get("latest_yoy_pct") is not None]
    if latest:
        hi = max(latest, key=lambda s: s["latest_yoy_pct"])
        lo = min(latest, key=lambda s: s["latest_yoy_pct"])
        out.append({
            "type": "latest_actual", "sector": hi["name"],
            "text": (f"In the latest published month ({hi['latest_label']}), "
                     f"{hi['name']} grew fastest year-on-year ({fmt(hi['latest_yoy_pct'])}) "
                     f"and {lo['name']} was weakest ({fmt(lo['latest_yoy_pct'])})."),
            "evidence": {hi["name"]: hi["latest_yoy_pct"], lo["name"]: lo["latest_yoy_pct"]}})

    # 7. Did the prediction intervals contain the actual values in the hold-out test?
    n = sum(s.get("holdout_points") or 0 for s in summaries)
    if n:
        hit = sum(s.get("holdout_inside_interval") or 0 for s in summaries)
        nominal = round(INTERVAL_NOMINAL * 100)
        verdict = ("close to" if abs(hit / n * 100 - nominal) <= 10 else
                   "below" if hit / n * 100 < nominal else "above")
        meaning = {"close to": "the bands look reasonably calibrated",
                   "below": "the shaded bands understate the real uncertainty",
                   "above": "the bands are on the cautious (wide) side"}[verdict]
        out.append({
            "type": "calibration", "sector": None,
            "text": (f"In the hold-out test, {hit} of {n} actual values ({hit / n * 100:.0f}%) "
                     f"fell inside the {nominal}% prediction intervals, {verdict} the "
                     f"{nominal}% expected: {meaning}."),
            "evidence": {"inside": hit, "total": n}})

    # 8. Model reliability warning
    weak = [s for s in summaries if s.get("beats_best_baseline") is False]
    if weak:
        names = ", ".join(f"{s['name']} (beaten by {s['best_baseline']})" for s in weak)
        out.append({
            "type": "reliability", "sector": None,
            "text": (f"Treat forecasts for {len(weak)} series with extra caution: in back-tests "
                     f"Prophet was less accurate than a simple baseline for {names}."),
            "evidence": {s["name"]: s["best_baseline"] for s in weak}})
    return out
