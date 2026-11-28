"""Matched DK1 price backtest with and without historically published load proxies."""

from argparse import ArgumentParser
from datetime import UTC, date, datetime, time
import json
from pathlib import Path
from statistics import mean
from time import sleep

import lightgbm as lgb
import numpy as np

from ems.baselines import recent_days, recent_prediction
from ems.config import Settings
from ems.coupling import charging_regret
from ems.db import engine_for, jsonable
from ems.features import PriceBook, SignalBook, feature_row, local_lag
from ems.germany import GERMANY_FEATURES, germany_row
from ems.sources import HTTP, SMARD_URL, number
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc, utcnow
from ems.training import metrics


LOAD_START = datetime(2024, 11, 1, tzinfo=UTC)
FIRST_ISSUE = date(2025, 1, 1)
FOLDS = (date(2026, 1, 19), date(2026, 4, 6), date(2026, 8, 3), date(2026, 10, 15))
TEST_DAYS = 21
HORIZON = 168
LOAD_DELAY = {"DK1": 21 * DAY, "DE": 2 * DAY}
LOAD_SOURCE = {"DK1": "Energinet ProductionConsumptionSettlement", "DE": "SMARD Netzlast 410"}
LOAD_FEATURES = ("same_hour_recent_weeks", "recent_week_mean", "change_from_previous_week")
LOAD_GROUPS = {area: tuple(f"{area}_{name}" for name in LOAD_FEATURES) for area in ("DK1", "DE")}
LOAD_VARIANTS = {"control": (), "dk1_load": ("DK1",), "de_load": ("DE",), "dk1_and_de_load": ("DK1", "DE")}
CONTROL_FEATURES = tuple(
    name for name in GERMANY_FEATURES
    if name not in {"load_mw", "de_load_forecast_mw", "de_recent_load_mw", "de_industry_output_index"}
)
CONTROL_INDEX = tuple(GERMANY_FEATURES.index(name) for name in CONTROL_FEATURES)


def download_load(path):
    end = utcnow()
    with HTTP() as http:
        payload = http.get(
            "https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement",
            params={"start": LOAD_START.date().isoformat(), "end": end.date().isoformat(),
                    "filter": json.dumps({"PriceArea": ["DK1"]}), "limit": 0,
                    "columns": "HourUTC,GrossConsumptionMWh", "sort": "HourUTC"},
        ).json()
        dk1 = {utc(row["HourUTC"], assume_utc=True): float(row["GrossConsumptionMWh"])
               for row in payload["records"] if number(row["GrossConsumptionMWh"]) is not None}
        print(f"DK1: {len(dk1)} observed hours", flush=True)

        smard = f"{SMARD_URL}/410/DE"
        index = http.get(f"{smard}/index_hour.json").json()["timestamps"]
        de = {}
        for start in index:
            window = datetime.fromtimestamp(start / 1000, UTC)
            if not LOAD_START - 7 * DAY <= window <= end:
                continue
            series = http.get(f"{smard}/410_DE_hour_{start}.json").json()["series"]
            de.update({datetime.fromtimestamp(ts / 1000, UTC): float(value)
                       for ts, value in series if number(value) is not None})
            sleep(.4)
        de = {hour: value for hour, value in de.items() if LOAD_START <= hour and hour + HOUR <= end}
        print(f"DE: {len(de)} observed hours", flush=True)

    if min(len(dk1), len(de)) < 365 * 24:
        raise ValueError("Each source must cover at least one year")
    archive = {"retrieved_at": end.isoformat(), "series": {
        area: {hour.isoformat(): value for hour, value in sorted(rows.items())}
        for area, rows in (("DK1", dk1), ("DE", de))
    }}
    path.write_text(json.dumps(archive), encoding="utf-8")


def recent_load(rows, origin, delay):
    cutoff = floor_hour(origin - delay)
    weeks = [[rows[hour] for hour in hours_between(cutoff - (week + 1) * 7 * DAY, cutoff - week * 7 * DAY)
              if hour in rows] for week in (0, 1)]
    means = [mean(values) if len(values) >= 144 else np.nan for values in weeks]
    return means[0], means[0] - means[1]


def load_profile(rows, origin, target, delay):
    # The availability estimate is applied to interval end, before looking up a value.
    same_hour = []
    for weeks in range(1, 9):
        hour = local_lag(target, 7 * weeks)
        if hour + HOUR + delay <= origin and hour in rows:
            same_hour.append(rows[hour])
    return mean(same_hour[:4]) if same_hour else np.nan


def read_market(book, signals, load, end, *, first_issue=FIRST_ISSUE, folds=FOLDS, last_issue=None):
    all_rows = []
    day = first_issue
    last = last_issue or folds[-1] + (TEST_DAYS - 1) * DAY
    while day <= last:
        origin = datetime.combine(day, time(14), COPENHAGEN).astimezone(UTC)
        # Approximate a normal auction day without exposing tomorrow's realized spot prices.
        anchor = local_midnight(day + 2 * DAY)
        recent = {area: recent_load(rows, origin, LOAD_DELAY[area]) for area, rows in load.items()}
        days_rows = []
        for lead in range(1, HORIZON + 1):
            target = anchor + (lead - 1) * HOUR
            actual = book.hour("DK1", target, end, proxy=True)
            if actual is None:
                continue
            base, baseline, _, _ = feature_row(book, signals, origin, target, True, focus_germany=True)
            if baseline is None:
                continue
            control, has_weather, _ = germany_row(book, signals, origin, target, base, True)
            extra = tuple(
                (load_profile(rows, origin, target, LOAD_DELAY[area]), *recent[area])
                for area, rows in load.items()
            )
            row = (origin, lead, [control[index] for index in CONTROL_INDEX], actual.eur, baseline, None)
            days_rows.append((day, target, row, extra, has_weather))
        if len(days_rows) == HORIZON:
            all_rows.extend(days_rows)
        day += DAY
    return all_rows


def evaluate(book, samples, *, groups=LOAD_GROUPS, variants=LOAD_VARIANTS, folds=FOLDS, subsets=None,
             window_lengths=None, include_recent=False, blends=None, charging_horizons=(), fit_filter=None,
             test_swaps=None, record_forecasts=None):
    args = dict(objective="regression", metric="l1", learning_rate=.045, num_leaves=31,
                min_data_in_leaf=100, feature_fraction=1., seed=17, num_threads=2,
                deterministic=True, force_col_wise=True, verbosity=-1)
    group_index = {name: i for i, name in enumerate(groups)}
    swaps_by_model = {name: {} for name in variants}
    for name, (reference, selected) in (test_swaps or {}).items():
        if sum(len(groups[group]) for group in selected) != sum(len(groups[group]) for group in variants[reference]):
            raise ValueError(f"Forecast substitution changes the feature count of {reference}")
        swaps_by_model[reference][name] = tuple(group_index[group] for group in selected)
    references = ("seasonal_baseline", "recent_baseline") if include_recent else ("seasonal_baseline",)
    combined = {name: [] for name in (*references, *variants, *(blends or {}), *(test_swaps or {}))}
    windows = {first: first + (window_lengths or {}).get(first, TEST_DAYS) * DAY for first in folds}
    combined_rows, by_window = [], {}
    subset_flags = {name: [] for name in (subsets or {})}
    weather_pairs = []
    for first, until in windows.items():
        fold_issue = datetime.combine(first, time(14), COPENHAGEN).astimezone(UTC)
        fit, labels = [], []
        for item in samples:
            day, target, row, _, _ = item
            if not first - 365 * DAY <= day < first or target + HOUR + 2 * DAY > fold_issue:
                continue
            if fit_filter is not None and not fit_filter(item, fold_issue):
                continue
            available = book.hour("DK1", target, fold_issue, proxy=True)
            if available is not None:
                fit.append(item)
                labels.append(available.eur - row[4])
        test = [item for item in samples if first <= item[0] < until]
        if len(fit) < 1000 or len(test) != (until - first).days * HORIZON:
            raise ValueError(f"Incomplete fold {first}: {len(fit)} train, {len(test)} test")

        test_rows = [item[2] for item in test]
        for name, select_row in (subsets or {}).items():
            subset_flags[name].extend(select_row(item) for item in test)
        weather_active = [item[4] for item in test]
        prices = np.asarray([row[4] for row in test_rows])
        predictions = {"seasonal_baseline": prices}
        if include_recent:
            profiles = {origin: recent_days(book, origin, proxy=True) for origin in {row[0] for row in test_rows}}
            predictions["recent_baseline"] = np.asarray([
                recent_prediction(profiles[row[0]], row[4], row[0], target)[0]
                for _, target, row, _, _ in test
            ])
        for name, selected in variants.items():
            feature_names = [*CONTROL_FEATURES, *(feature for group in selected for feature in groups[group])]
            indexes = tuple(group_index[group] for group in selected)

            def matrix(items, selected_indexes):
                return np.asarray([[*row[2], *(value for i in selected_indexes for value in extras[i])]
                                   for _, _, row, extras, _ in items], dtype=float)

            model = lgb.train(args, lgb.Dataset(matrix(fit, indexes), label=labels, feature_name=feature_names),
                              num_boost_round=240)
            predictions[name] = prices + model.predict(matrix(test, indexes), num_threads=2)
            for swapped_name, swapped_indexes in swaps_by_model[name].items():
                predictions[swapped_name] = prices + model.predict(matrix(test, swapped_indexes), num_threads=2)
        for name, (model, reference) in (blends or {}).items():
            predictions[name] = (predictions[model] + predictions[reference]) / 2
        if record_forecasts is not None:
            record_forecasts(first, test, predictions)

        by_window[first.isoformat()] = {"training_rows": len(fit), "test_rows": len(test),
                                       "weather_rows": sum(weather_active), "scores": {}}
        for name, values in predictions.items():
            by_window[first.isoformat()]["scores"][name] = score(values, test_rows, charging_horizons=charging_horizons)
            combined[name].extend(values.tolist())
        combined_rows.extend(test_rows)
        weather_pairs.extend(weather_active)
        print(f"{first}: finished {len(test)} matched hours", flush=True)

    coverage = {}
    matched_test = [item for item in samples if any(first <= item[0] < until for first, until in windows.items())]
    for group, features in groups.items():
        i = group_index[group]
        coverage[group] = {name: sum(np.isfinite(item[3][i][j]).item() for item in matched_test) / len(matched_test)
                           for j, name in enumerate(features)}
    weather_rows = [row for row, available in zip(combined_rows, weather_pairs, strict=True) if available]
    weather_subset = {}
    if weather_rows:
        for name, values in combined.items():
            matched = [value for value, available in zip(values, weather_pairs, strict=True) if available]
            weather_subset[name] = metrics(matched, weather_rows)["mae"]

    result = {"scores": {name: score(values, combined_rows, charging_horizons=charging_horizons)
                         for name, values in combined.items()},
              "by_window": by_window, "load_feature_test_coverage": coverage,
              "complete_weather_subset": {"rows": len(weather_rows), "mae": weather_subset}}
    if subset_flags:
        actual = np.asarray([row[3] for row in combined_rows])
        result["subsets"] = {}
        for name, flags in subset_flags.items():
            mask = np.asarray(flags, dtype=bool)
            result["subsets"][name] = {
                "rows": int(mask.sum()),
                "mae": {model: float(np.abs(np.asarray(values)[mask] - actual[mask]).mean())
                        for model, values in combined.items()} if mask.any() else {},
            }
    return result


def score(values, rows, *, charging_horizons=()):
    report = metrics(values, rows)
    result = {"rows": report["n"], "mae": report["mae"], "rmse": report["rmse"],
            "charging": charging_regret(values, rows),
            "mae_by_forecast_day": {
                str(day + 1): float(np.mean([abs(value - row[3]) for value, row in zip(values, rows, strict=True)
                                            if (row[1] - 1) // 24 == day])) for day in (0, 1, 2, 4, 6)
            }}
    if charging_horizons:
        result["charging_by_horizon_hours"] = {str(hours): charging_regret(values, rows, horizon_hours=hours)
                                                for hours in charging_horizons}
    return result


def benchmark(archive_path, output):
    raw = json.loads(archive_path.read_text(encoding="utf-8"))
    load = {area: {utc(hour): value for hour, value in raw["series"][area].items()} for area in ("DK1", "DE")}
    end = utcnow()
    start = local_midnight(FIRST_ISSUE)
    engine = engine_for(Settings())
    with engine.connect() as conn:
        book = PriceBook.load(conn, start - 35 * DAY, end, end, ("DK1", "DE"))
        signals = SignalBook.load(conn, start, end, end, training=True)
    samples = read_market(book, signals, load, end)
    report = evaluate(book, samples)
    report["load_feature_test_coverage"] = {
        area: {feature: report["load_feature_test_coverage"][area][f"{area}_{feature}"] for feature in LOAD_FEATURES}
        for area in load
    }
    report.update(mode="historical_availability_proxy", retrieved_at=raw["retrieved_at"],
                  assumptions={"origin": "14:00 Europe/Copenhagen", "anchor": "midnight after tomorrow",
                               "forecast_hours": HORIZON, "price_proxy_after_delivery_hours": 48,
                               "actual_load_delay_days": {area: delay.days for area, delay in LOAD_DELAY.items()},
                               "original_load_versions_available": False},
                  sources={area: {"name": LOAD_SOURCE[area], "hours": len(rows),
                                  "first": min(rows), "last": max(rows)} for area, rows in load.items()})
    output.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.download:
        download_load(options.archive)
    else:
        if options.output is None:
            parser.error("--output is required to run the benchmark")
        benchmark(options.archive, options.output)
