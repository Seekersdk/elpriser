"""Measure whether German wind-model disagreement predicts DK1 price errors."""

from argparse import ArgumentParser
from datetime import date, datetime, time
import json
from pathlib import Path

import numpy as np

from ems.db import jsonable
from ems.timebase import COPENHAGEN, DAY, HOUR, utc
from scripts.compare_german_wind_price import LEAD_BANDS, prepare_wind_inputs
from scripts.compare_load_signals import CONTROL_FEATURES, evaluate, score
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_prospective_restload import GROUPS as PRICE_GROUPS, gas_pressure
from scripts.compare_residual_load import FOLDS, gas_at, gas_series, residual_load
from scripts.compare_wind_regions import download_weather_runs


NOVEMBER_START = date(2026, 11, 11)
NOVEMBER_DAYS = 5
NOVEMBER_WEATHER = "wind-disagreement-archive"
NOVEMBER_RUNS = tuple(utc(f"2026-11-{day:02}T00:00Z") for day in (6, 8, 10, 12, 14))
BASE = ("dk1", "de", "gas", "pressure")
GROUPS = {name: PRICE_GROUPS[name] for name in BASE}
GROUPS.update(winds=("de_original_wind_mw", "de_regional_wind_mw"),
              difference=("de_regional_minus_original_wind_mw", "de_wind_disagreement_mw"))
VARIANTS = {"original": BASE, "both_winds": (*BASE, "winds"), "wind_disagreement": (*BASE, "winds", "difference"),
            "charging_reference": BASE[:3]}
BLENDS = {"current_charging_blend": ("charging_reference", "recent_baseline"),
          "wind_disagreement_blend": ("wind_disagreement", "recent_baseline")}


def band_for_lead(lead):
    return next(index for index, (first, last) in enumerate(LEAD_BANDS) if first <= lead <= last)


def disagreement_thresholds(day, features):
    history = {}
    for issue, band, high_load, gap in features:
        if issue < day and np.isfinite(gap):
            history.setdefault((band, high_load), []).append(gap)
    result = {}
    for key, values in history.items():
        if len(values) >= 100:
            low, high = np.percentile(values, (25, 75))
            if high > low:
                result[key] = (float(low), float(high))
    return result


def classify_gap(gap, thresholds):
    if not np.isfinite(gap) or thresholds is None:
        return None
    low, high = thresholds
    return "high" if gap >= high else "low" if gap <= low else "middle"


def evaluate_risk_labels(records):
    by_stratum = {}
    for record in records:
        stratum = by_stratum.setdefault((record["band"], record["high_load"]), {name: [] for name in ("high", "low")})
        if record["gap_level"] in stratum:
            stratum[record["gap_level"]].append(abs(record["error"]))
    summary = []
    for (band, high_load), groups in sorted(by_stratum.items()):
        if groups["high"] and groups["low"]:
            summary.append({"lead_hours": LEAD_BANDS[band], "high_german_restload": high_load,
                            "hours_high_gap": len(groups["high"]), "hours_low_gap": len(groups["low"]),
                            "mae_high_gap": float(np.mean(groups["high"])), "mae_low_gap": float(np.mean(groups["low"]))})
    def pool(cells):
        if not cells:
            return None
        weights = [min(cell["hours_high_gap"], cell["hours_low_gap"]) for cell in cells]
        return {name: float(np.average([cell[name] for cell in cells], weights=weights))
                for name in ("mae_high_gap", "mae_low_gap")}

    return {"strata": summary, "balanced": pool(summary),
            "balanced_high_restload": pool([cell for cell in summary if cell["high_german_restload"]])}


def residual_bounds(records):
    if len({row["target"].date() for row in records}) < 14:
        return None
    return np.quantile([row["error"] for row in records], (.1, .9)).tolist()


def interval_metrics(intervals):
    bounds = np.asarray(intervals, dtype=float)
    lower, upper, actual = bounds.T
    width = upper - lower
    score = width + 10 * np.maximum(lower - actual, 0) + 10 * np.maximum(actual - upper, 0)
    return {"hours": len(intervals), "coverage": float(np.mean((lower <= actual) & (actual <= upper))),
            "mean_width_eur_mwh": float(width.mean()), "interval_score_eur_mwh": float(score.mean())}


def calibrate_november(history, check, cutoff):
    history = [row for row in history if row["target"] + HOUR + 2 * DAY <= cutoff and row["gap_level"] is not None]
    intervals = {"lead_only": [], "lead_and_disagreement": []}
    fitted = 0
    for band in range(len(LEAD_BANDS)):
        past = [row for row in history if row["band"] == band]
        base = residual_bounds(past)
        if base is None:
            continue
        conditioned = {high: residual_bounds([row for row in past if (row["gap_level"] == "high") == high])
                       for high in (True, False)}
        for row in check:
            if row["band"] != band or row["gap_level"] is None:
                continue
            bounds = conditioned[row["gap_level"] == "high"]
            fitted += bounds is not None
            intervals["lead_only"].append((*base, row["error"]))
            intervals["lead_and_disagreement"].append((*(bounds or base), row["error"]))
    return {"eligible_history_hours": len(history), "conditioned_hours": fitted,
            "scores": {name: interval_metrics(values) for name, values in intervals.items() if values}}


def cohort_score(forecasts):
    rows = [item[2] for items, _ in forecasts for item in items]
    return {name: score(np.concatenate([series[name] for _, series in forecasts]), rows, charging_horizons=(24, 48))
            for name in forecasts[0][1]}


def benchmark(directory):
    if not all((directory / NOVEMBER_WEATHER / run.strftime("%Y-%m-%dT%H-%M.json")).is_file()
               for run in NOVEMBER_RUNS):
        raise ValueError("Download the November weather archive with --download-november first")
    last_issue = NOVEMBER_START + (NOVEMBER_DAYS - 1) * DAY
    book, samples, _, retrieved, dk1, german, regional, run_count = prepare_wind_inputs(
        directory, last_issue=last_issue, extra_cache=NOVEMBER_WEATHER)
    dk_load, de_load = residual_load(dk1), residual_load(german)
    cutoff = float(np.nanpercentile([de_load[i] for i, item in enumerate(samples) if item[0] < FOLDS[0]], 75))
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    days = sorted(gas)
    gas_by_issue = {origin: gas_at(origin, gas, days) for origin in {item[2][0] for item in samples}}
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    candidates, risk_features, risk_by_target = [], [], {}
    for i, (issue, target, row, _, weather) in enumerate(samples):
        row[2][ttf] = None
        gas_input = gas_by_issue[row[0]]
        gap = regional[i] - german[i, 1]
        fields = ((dk_load[i],), (de_load[i],), gas_input, gas_pressure(de_load[i], cutoff, gas_input[0]),
                  (german[i, 1], regional[i]), (gap, abs(gap)))
        candidates.append((issue, target, row, fields, weather))
        risk = (issue, band_for_lead(row[1]), bool(de_load[i] >= cutoff), abs(gap))
        risk_features.append(risk)
        risk_by_target[(issue, target)] = risk
    predictions, forecasts = {}, {}

    def retain(first, items, values):
        forecasts[first] = (items, values)
        thresholds = disagreement_thresholds(first, risk_features)
        records = []
        for item, estimate in zip(items, values["original"], strict=True):
            issue, target, row, *_ = item
            _, band, high_load, gap = risk_by_target[(issue, target)]
            level = classify_gap(gap, thresholds.get((band, high_load)))
            records.append({"target": target, "band": band, "high_load": high_load, "gap_level": level,
                            "error": float(row[3] - estimate)})
        predictions[first] = records

    result = evaluate(book, candidates, groups=GROUPS, variants=VARIANTS, folds=(*FOLDS, NOVEMBER_START),
                      window_lengths={NOVEMBER_START: NOVEMBER_DAYS}, include_recent=True, blends=BLENDS,
                      charging_horizons=(24, 48), record_forecasts=retain)
    november = forecasts[NOVEMBER_START]
    nov_mask = np.asarray([item[0] == last_issue for item in november[0]])
    final_issuance = ([item for item in november[0] if item[0] == last_issue],
                      {name: values[nov_mask] for name, values in november[1].items()})
    dev_records = [record for first in FOLDS for record in predictions[first]]
    nov_records = predictions[NOVEMBER_START]
    cutoff_nov = datetime.combine(NOVEMBER_START, time(14), COPENHAGEN)
    report = {"mode": "historical_availability_proxy", "archived_weather_runs": run_count,
              "observations_retrieved_at": retrieved, "german_restload_p75_mw_before_july": cutoff,
              "price": {"development": cohort_score([forecasts[first] for first in FOLDS]),
                        "november": cohort_score([november]), "newest_issue": cohort_score([final_issuance]),
                        "by_window": result["by_window"], "coverage": result["load_feature_test_coverage"]},
              "risk": {"development": evaluate_risk_labels(dev_records), "november": evaluate_risk_labels(nov_records)},
              "november_intervals": calibrate_november(dev_records, nov_records, cutoff_nov),
              "assumptions": {"test": "Four reused development folds and five November issues with separate delivery periods; "
                                      "first four November issues used by previous model studies",
                              "risk": "Earlier 25th and 75th percentile of wind disagreement by lead and expected restload",
                              "intervals": "80 percent residual intervals fitted on delivered development rows by November issue"}}
    (directory / "wind-disagreement-dk1.json").write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--download-november", action="store_true")
    args = parser.parse_args()
    if args.download_november:
        download_weather_runs(args.directory, runs=NOVEMBER_RUNS, cache_name=NOVEMBER_WEATHER)
    else:
        benchmark(args.directory)
