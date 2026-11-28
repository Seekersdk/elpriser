"""Cross-fit predicted electricity demand, wind and solar before predicting prices."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from datetime import UTC, date, datetime, time
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ems.config import Settings
from ems.db import engine_for, jsonable
from ems.features import PriceBook, SignalBook
from ems.market_calendar import CALENDAR_FEATURES
from ems.sources import HTTP, number
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, local_midnight, utc, utcnow
from scripts.compare_load_signals import CONTROL_FEATURES, HORIZON, LOAD_DELAY, TEST_DAYS, evaluate, load_profile, read_market
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_no2_price_signals import GROUPS as CABLE_GROUPS, capacity_at, capacity_versions


LABEL_START = date(2026, 1, 1)
FIRST_STAGE = date(2026, 5, 25)
FOLDS = (date(2026, 7, 6), date(2026, 8, 3), date(2026, 9, 7), date(2026, 10, 15))
REFIT_DAYS = 28
STAGE_PARAMS = dict(objective="regression_l1", learning_rate=.07, num_leaves=24, min_data_in_leaf=65,
                    num_threads=2, seed=17, deterministic=True, force_col_wise=True, verbosity=-1)
LOW_IMPORT_CAPACITY_MW = 1000
GAS_DAY_DELAY = 2 * DAY
GAS_FEATURES = ("the_gas_price_eur_mwh", "the_gas_change_7d_eur_mwh")
COMPONENTS = ("load_mw", "wind_mw", "solar_mw")
AREAS = ("DK1", "DE")
EDS_COLUMNS = (
    "GrossConsumptionMWh", "OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh",
    "OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh",
    "SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh",
)
GROUPS = {"dk1": ("dk1_predicted_residual_load_mw",), "de": ("de_predicted_residual_load_mw",),
          "capacity": CABLE_GROUPS["capacity"]}
VARIANTS = {"control": (), "dk1_restload": ("dk1",), "de_restload": ("de",),
            "both_restloads": ("dk1", "de"), "restloads_and_capacity": ("dk1", "de", "capacity")}
COMMON = {"hour", "weekday", "month", "is_weekend", "lead", *CALENDAR_FEATURES}
AREA_COLUMNS = {
    area: tuple(i for i, name in enumerate(CONTROL_FEATURES) if
                name in COMMON or name.startswith(prefixes))
    for area, prefixes in (("DK1", ("dk1_",)), ("DE", ("de_north_", "de_ruhr_")))
}


def download_dk1(http, end):
    payload = http.get("https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement", params={
        "start": LABEL_START.isoformat(), "end": end.isoformat(), "limit": 0,
        "filter": json.dumps({"PriceArea": ["DK1"]}), "columns": ",".join(("HourUTC", *EDS_COLUMNS)),
    }).json()
    result = {}
    for row in payload["records"]:
        parts = [number(row[column]) for column in EDS_COLUMNS]
        if all(value is not None for value in parts):
            # Each row covers one hour, so MWh over that hour is numerically equal to average MW.
            hour = utc(row["HourUTC"], assume_utc=True)
            result[hour.isoformat()] = (parts[0], sum(parts[1:5]), sum(parts[5:]))
    return result


def german_hourly(payload):
    step = payload["interval_minutes"]
    if payload["unit"] != "MW" or step not in (15, 30, 60):
        raise ValueError("Unexpected units or resolution in Energy-Charts")
    by_hour = defaultdict(dict)
    for row in payload["data"]:
        valid = utc(row["timestamp"])
        values = row["values"]
        load, onshore, offshore, solar = map(number, (values["load"], values["wind_onshore"],
                                                      values["wind_offshore"], values["solar"]))
        if all(value is not None for value in (load, onshore, offshore, solar)):
            by_hour[floor_hour(valid)][valid] = (load, onshore + offshore, solar)
    return {hour.isoformat(): np.mean(tuple(intervals.values()), axis=0).tolist()
            for hour, intervals in by_hour.items() if len(intervals) == 60 // step}


def download(path):
    last_day = min(utcnow().astimezone(COPENHAGEN).date(), FOLDS[-1] + (TEST_DAYS + 8) * DAY)
    with HTTP() as http:
        dk1 = download_dk1(http, last_day)
        print(f"DK1: {len(dk1)} complete observed hours", flush=True)
        payload = http.get("https://api.energy-charts.info/v2/public_power",
                           params={"country": "de", "start": LABEL_START.isoformat(),
                                   "end": last_day.isoformat()}).json()
        de = german_hourly(payload)
        print(f"DE: {len(de)} complete observed hours", flush=True)
    if min(len(dk1), len(de)) < 24 * 180:
        raise ValueError("Too few complete load, wind and solar observations")
    path.write_text(json.dumps({"retrieved_at": utcnow().isoformat(), "series": {"DK1": dk1, "DE": de}}),
                    encoding="utf-8")


def residual_load(components):
    return components[..., 0] - components[..., 1] - components[..., 2]


def gas_series(records):
    prices = {}
    for row in records:
        value = number(row.get("THEPriceDKK_kWh"))
        rate = number(row.get("ExchangeRateEUR_DKK"))
        if value is None or rate is None or rate <= 0:
            continue
        gas_day = date.fromisoformat(row["GasDay"][:10])
        # Energinet quotes DKK per 100 EUR and energy prices per kWh.
        prices[gas_day] = value * 100_000 / rate
    return prices


def gas_at(origin, prices, days):
    latest_allowed = origin.astimezone(COPENHAGEN).date() - GAS_DAY_DELAY
    i = bisect_right(days, latest_allowed) - 1
    if i < 0 or latest_allowed - days[i] > 3 * DAY:
        return np.nan, np.nan
    comparison_day = days[i] - 7 * DAY
    previous = bisect_right(days, comparison_day) - 1
    change = prices[days[i]] - prices[days[previous]] if previous >= 0 and comparison_day - days[previous] <= 3 * DAY else np.nan
    return prices[days[i]], change


def component_labels(samples, observations, cutoff, delay):
    return [index for index, (_, target, row, _, supported) in enumerate(samples)
            if supported and row[0] < cutoff and target + HOUR + delay <= cutoff and target in observations]


def crossfit_components(samples, area, observed):
    return crossfit_targets(samples, area, observed, clip_nonnegative=True)


def crossfit_targets(samples, area, observed, *, clip_nonnegative=False):
    """Every price feature comes from a model fitted before its simulated issue."""
    delay = LOAD_DELAY[area]
    columns = AREA_COLUMNS[area]
    target_count = len(next(iter(observed.values())))
    lagged = [{hour: vector[index] for hour, vector in observed.items()} for index in range(target_count)]
    bases = np.asarray([[load_profile(values, row[0], target, delay) for values in lagged]
                        for _, target, row, _, _ in samples], dtype=float)
    weather = np.asarray([[row[2][index] for index in columns] for _, _, row, _, _ in samples], dtype=float)
    estimates = np.full((len(samples), target_count), np.nan)
    training_counts = {}
    refit_day = FIRST_STAGE
    while refit_day <= samples[-1][0]:
        cutoff = datetime.combine(refit_day, time(14), COPENHAGEN).astimezone(UTC)
        fit = component_labels(samples, observed, cutoff, delay)
        predict = [i for i, (day, _, _, _, supported) in enumerate(samples)
                   if supported and refit_day <= day < refit_day + REFIT_DAYS * DAY]
        if predict and len({samples[i][1].date() for i in fit}) >= 14:
            labels = np.asarray([observed[samples[i][1]] for i in fit])
            for index in range(target_count):
                matrix = np.column_stack((weather, bases[:, index]))
                model = lgb.train(STAGE_PARAMS, lgb.Dataset(matrix[fit], label=labels[:, index]), num_boost_round=160)
                prediction = model.predict(matrix[predict], num_threads=2)
                estimates[predict, index] = np.maximum(0, prediction) if clip_nonnegative else prediction
            training_counts[refit_day.isoformat()] = len(fit)
        refit_day += REFIT_DAYS * DAY
    return estimates, bases, training_counts


def component_scores(samples, observed, estimates, base):
    matched = [i for i, (day, target, _, _, _) in enumerate(samples)
               if target in observed and any(start <= day < start + TEST_DAYS * DAY for start in FOLDS)
               and np.isfinite(estimates[i]).all() and np.isfinite(base[i]).all()]
    if not matched:
        raise ValueError("No matched prospective restload forecasts in price holdouts")
    outcomes = np.asarray([observed[samples[i][1]] for i in matched])
    forecasts = estimates[matched]
    scores = {}
    for name, predictions in (("weather_and_calendar", forecasts), ("recent_weeks_profile", base[matched])):
        component_errors = np.abs(predictions - outcomes).mean(axis=0)
        scores[name] = {**dict(zip(COMPONENTS, component_errors.tolist(), strict=True)),
                        "restload_mw": float(np.abs(residual_load(predictions) - residual_load(outcomes)).mean())}
    load_actual = residual_load(outcomes)
    load_estimate = residual_load(forecasts)
    leads = (np.asarray([samples[i][2][1] for i in matched]) - 1) // 24 + 1
    by_day = {}
    for day in range(1, 8):
        mask = leads == day
        if not mask.any():
            continue
        errors = forecasts[mask] - outcomes[mask]
        by_day[str(day)] = {
            "rows": int(mask.sum()),
            **dict(zip(COMPONENTS, np.abs(errors).mean(axis=0).tolist(), strict=True)),
            "restload_mw": float(np.abs(residual_load(errors)).mean()),
        }

    past_estimates = residual_load(estimates[[day < FOLDS[0] for day, *_ in samples]])
    history = past_estimates[np.isfinite(past_estimates)]
    high = {}
    if len(history) >= 100:
        cutoff = float(np.percentile(history, 75))
        actual_high = load_actual >= cutoff
        predicted_high = load_estimate >= cutoff
        true_positive = int(np.sum(actual_high & predicted_high))
        high = {
            "threshold_mw": cutoff, "actual_high": int(actual_high.sum()),
            "predicted_high": int(predicted_high.sum()), "true_positive": true_positive,
            "recall": true_positive / int(actual_high.sum()) if actual_high.any() else None,
            "precision": true_positive / int(predicted_high.sum()) if predicted_high.any() else None,
        }
    return {
        "rows": len(matched), "mae": scores, "mae_by_forecast_day": by_day,
        "avg_actual_total_load_mw": float(outcomes[:, 0].mean()),
        "actual_restload_percentiles_mw": np.percentile(load_actual, [10, 50, 90]).tolist(),
        "restload_bias_mw": float((load_estimate - load_actual).mean()),
        "high_restload": high,
    }


def price_shape(samples):
    """Descriptive price slopes on holdout forecasts, after removing each issue's level."""
    restloads = np.asarray([[extras[0][0], extras[1][0]] for _, _, _, extras, _ in samples]) / 1000
    before_test = np.asarray([day < FOLDS[0] for day, *_ in samples])
    history = restloads[before_test & np.isfinite(restloads).all(axis=1)]
    if len(history) < 100:
        return {"state": "insufficient_history", "groups": {}}
    cuts = np.percentile(history, 75, axis=0)
    by_issue = defaultdict(list)
    for i, (day, _, row, extras, _) in enumerate(samples):
        if any(first <= day < first + TEST_DAYS * DAY for first in FOLDS):
            if np.isfinite(restloads[i]).all() and np.isfinite(extras[2][0]):
                by_issue[row[0]].append((i, row[3], extras[2][0] <= LOW_IMPORT_CAPACITY_MW))

    result = {}
    for restricted in (False, True):
        centered = []
        for rows in by_issue.values():
            if rows[0][2] != restricted:
                continue
            indexes, prices, _ = zip(*rows, strict=True)
            levels = restloads[list(indexes)]
            curve = np.column_stack((levels, np.maximum(levels - cuts, 0), prices))
            centered.append(curve - curve.mean(axis=0))
        if len(centered) < 10:
            continue
        observations = np.concatenate(centered)
        slopes, _, rank, _ = np.linalg.lstsq(observations[:, :4], observations[:, 4], rcond=None)
        if rank == 4:
            result["restricted" if restricted else "other"] = {
                "origins": len(centered),
                "rows": len(observations),
                "eur_mwh_per_gw": {area: {"below_cut": float(slopes[i]),
                                           "above_cut": float(slopes[i] + slopes[i + 2])}
                                    for i, area in enumerate(AREAS)},
            }
    return {"breakpoints_gw": dict(zip(AREAS, cuts.tolist(), strict=True)),
            "latest_min_import_capacity_threshold_mw": LOW_IMPORT_CAPACITY_MW, "groups": result}


def load_component_inputs(directory, *, last_issue=None):
    measured = read_json(directory / "residual-load-observations-source.json")
    observed = {area: {utc(hour): values for hour, values in measured["series"][area].items()} for area in AREAS}
    end = utcnow()
    start = local_midnight(LABEL_START)
    # A published day-ahead price can be an evaluation outcome before its delivery hour starts.
    price_end = max(end, local_midnight(last_issue + 2 * DAY) + HORIZON * HOUR) if last_issue else end
    engine = engine_for(Settings())
    with engine.connect() as conn:
        book = PriceBook.load(conn, start - 35 * DAY, price_end, end, ("DK1", "DE"))
        signals = SignalBook.load(conn, start, end, end, training=True)
    samples = read_market(book, signals, {}, end, first_issue=LABEL_START, folds=FOLDS, last_issue=last_issue)
    return book, samples, observed, measured["retrieved_at"]


def prepare_samples(directory, *, last_issue=None):
    book, samples, observed, retrieved = load_component_inputs(directory, last_issue=last_issue)
    results, component_diagnostics = {}, {}
    for area, observations in observed.items():
        forecast, baseline, counts = crossfit_components(samples, area, observations)
        results[area] = residual_load(forecast)
        component_diagnostics[area] = {**component_scores(samples, observations, forecast, baseline),
                                       "train_rows_by_refit": counts}
        print(f"{area}: predicted restload across {len(counts)} chronological fits", flush=True)
    observed_counts = {area: len(values) for area, values in observed.items()}
    return book, samples, results, component_diagnostics, observed_counts, retrieved


def benchmark(directory, *, gas_price_study=False):
    book, samples, results, component_diagnostics, observed_counts, retrieved = prepare_samples(directory)
    capacity = {} if gas_price_study else capacity_versions(
        read_json(directory / "skagerrak-jao-source.json")["records"])
    origins = {item[2][0] for item in samples}
    groups, variants, subsets = GROUPS, VARIANTS, None
    if gas_price_study:
        gas_prices = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
        gas_days = sorted(gas_prices)
        if not gas_days:
            raise ValueError("No usable Energinet THE quotes")
        by_issue = {origin: gas_at(origin, gas_prices, gas_days) for origin in origins}
        if not all(np.isfinite(gas[0]) for origin, gas in by_issue.items()
                   if any(first <= origin.astimezone(COPENHAGEN).date() < first + TEST_DAYS * DAY for first in FOLDS)):
            raise ValueError("German gas price coverage is incomplete in the matched holdouts")
        groups = {"dk1": GROUPS["dk1"], "de": GROUPS["de"], "gas": GAS_FEATURES}
        variants = {"control": (), "gas_price": ("gas",), "both_restloads": ("dk1", "de"),
                    "restloads_and_gas": ("dk1", "de", "gas")}
        cutoff = float(np.nanpercentile([results["DE"][i] for i, row in enumerate(samples) if row[0] < FOLDS[0]], 75))
        subsets = {"high_de_restload": lambda row: row[3][1][0] >= cutoff}
        # Isolate THE from any optional TTF feed the price control may otherwise have received.
        ttf_index = CONTROL_FEATURES.index("ttf_front_eur_mwh")
        for _, _, row, _, _ in samples:
            row[2][ttf_index] = None
    else:
        by_issue = {origin: capacity_at(capacity, origin) for origin in origins}
    candidates = [(day, target, row, ((results["DK1"][i],), (results["DE"][i],), by_issue[row[0]]), weather)
                  for i, (day, target, row, _, weather) in enumerate(samples)]
    report = evaluate(book, candidates, groups=groups, variants=variants, folds=FOLDS, subsets=subsets)
    report["feature_test_coverage"] = report.pop("load_feature_test_coverage")
    report.update(
        mode="historical_availability_proxy",
        component_forecast=component_diagnostics,
        observation_rows=observed_counts,
        observations_retrieved_at=retrieved,
        assumptions={
            "price_forecast": "168 hours after the ordinarily known day-ahead interval",
            "stage_refit_days": REFIT_DAYS, "weather": "archived ECMWF runs, existing run-plus-eight-hours rule",
            "label_delay_days": {area: delay.days for area, delay in LOAD_DELAY.items()},
            "settlement_revisions_reconstructed": False,
            "gas_price_tested": gas_price_study,
        },
    )
    if gas_price_study:
        report["assumptions"]["gas"] = (
            "Energinet daily THE, earliest use at D+2 00:00 Europe/Copenhagen; original publication and revisions unverified"
        )
        report["gas_source"] = {"source": "Energinet GasDailyBalancingPrice", "name": "THEPriceDKK_kWh",
                                "days": len(gas_days), "first": gas_days[0], "last": gas_days[-1],
                                "high_de_restload_threshold_mw": cutoff}
        filename = "gas-price-backtest.json"
    else:
        report["assumptions"]["capacity"] = "latest available next-day JAO Skagerrak curve summarized by direction"
        report["price_shape_holdout"] = price_shape(candidates)
        filename = "residual-load-price-backtest.json"
    (directory / filename).write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--gas-price-study", action="store_true")
    mode.add_argument("--components-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(args.directory / "residual-load-observations-source.json")
    elif args.components_only:
        _, _, _, diagnostics, _, _ = prepare_samples(args.directory)
        (args.directory / "residual-load-forecast-diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    else:
        benchmark(args.directory, gas_price_study=args.gas_price_study)
