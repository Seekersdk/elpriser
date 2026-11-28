"""Compare split and geographically weighted wind forecasts on archived weather runs."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from datetime import UTC, date, datetime, time
import json
from math import cos, radians
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sqlalchemy import select

from ems.config import Settings
from ems.db import engine_for, jsonable
from ems.features import PriceBook, SignalBook
from ems.schema import signals as signal_table
from ems.sources import HTTP, number
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, local_midnight, utc, utcnow
from scripts.compare_load_signals import CONTROL_FEATURES, LOAD_DELAY, TEST_DAYS, evaluate, load_profile, read_market
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_residual_load import (
    AREA_COLUMNS, AREAS, EDS_COLUMNS, FIRST_STAGE, FOLDS, GAS_FEATURES, LABEL_START, REFIT_DAYS, STAGE_PARAMS,
    component_labels, crossfit_components, gas_at, gas_series, residual_load,
)


# Coordinates represent groups of turbines, fixed before fitting any production data.
POINTS = {
    "dk1_north": (57.05, 9.65), "dk1_west": (56.05, 8.52), "dk1_east": (55.55, 10.15),
    "horns_rev": (55.64, 7.72), "vesterhav": (56.34, 8.00), "anholt": (56.60, 11.21),
    "de_schleswig": (54.15, 9.10), "de_lower_saxony": (52.95, 9.10),
    "de_northeast": (52.95, 13.35), "de_central_east": (51.40, 11.55),
    "de_west": (51.35, 8.45), "de_south": (49.65, 9.50),
    "de_north_sea": (54.12, 6.55), "de_baltic": (54.90, 13.85),
}
WIND_REGIONS = {"DK1": (("dk1_north", "dk1_west", "dk1_east"), ("horns_rev", "vesterhav", "anholt")),
                "DE": (("de_schleswig", "de_lower_saxony", "de_northeast", "de_central_east",
                        "de_west", "de_south"), ("de_north_sea", "de_baltic"))}
DE_CAPACITY = dict(zip((*WIND_REGIONS["DE"][0], *WIND_REGIONS["DE"][1]),
                       (9745, 14174, 13473, 9100, 11866, 9709, 7910, 1831), strict=True))
VARIANTS = ("original", "split_wind", "regional_wind")
SOURCE_URLS = {
    "dk1_observed": "https://www.energidataservice.dk/tso-electricity/ProductionConsumptionSettlement",
    "de_observed": "https://api.energy-charts.info/",
    "dk1_register": "https://ens.dk/media/8748/download",
    "de_onshore_capacity": ("https://www.fachagentur-wind-solar.de/fileadmin/Veroeffentlichungen/Wind/Analysen/"
                            "FA_Wind_Solar_Status_of_Onshore_Wind_Energy_Development_in_Germany_Year_2025.pdf"),
    "de_offshore_capacity": "https://www.windguard.com/year-2025.html",
    "archived_weather": "https://open-meteo.com/en/docs/single-runs-api",
}
ARCHIVE_FIRST_RUN = datetime(2026, 4, 1, tzinfo=UTC)
ARCHIVE_END_RUN = datetime(2026, 11, 6, tzinfo=UTC)


def save_json(path, payload):
    path.write_text(json.dumps(jsonable(payload), allow_nan=False) + "\n", encoding="utf-8")


def download_observations(path):
    last_day = FOLDS[-1] + (TEST_DAYS + 8) * DAY
    with HTTP() as http:
        dk_payload = http.get("https://api.energidataservice.dk/dataset/ProductionConsumptionSettlement", params={
            "start": LABEL_START.isoformat(), "end": last_day.isoformat(), "limit": 0,
            "filter": json.dumps({"PriceArea": ["DK1"]}), "columns": ",".join(("HourUTC", *EDS_COLUMNS[1:5])),
        }).json()
        de_payload = http.get("https://api.energy-charts.info/v2/public_power", params={
            "country": "de", "start": LABEL_START.isoformat(), "end": last_day.isoformat(),
        }).json()
    dk1 = {}
    for row in dk_payload["records"]:
        parts = [number(row[column]) for column in EDS_COLUMNS[1:5]]
        if all(value is not None for value in parts):
            # Hourly settlement MWh is numerically equal to hourly average MW.
            dk1[utc(row["HourUTC"], assume_utc=True).isoformat()] = (sum(parts[:2]), sum(parts[2:]))
    step = de_payload["interval_minutes"]
    if de_payload["unit"] != "MW" or step not in (15, 30, 60):
        raise ValueError("Unexpected units or resolution in Energy-Charts")
    de_hours = defaultdict(dict)
    for row in de_payload["data"]:
        target = utc(row["timestamp"])
        values = tuple(number(row["values"][field]) for field in ("wind_onshore", "wind_offshore"))
        if all(value is not None for value in values):
            de_hours[floor_hour(target)][target] = values
    de = {hour.isoformat(): np.mean(list(values.values()), axis=0).tolist()
          for hour, values in de_hours.items() if len(values) == 60 // step}
    if min(len(dk1), len(de)) < 24 * 180:
        raise ValueError("Insufficient wind observations")
    save_json(path, {"retrieved_at": utcnow(), "series": {"DK1": dk1, "DE": de}})


def production_share(observed, first_month):
    start = local_midnight(date(2026, first_month, 1))
    end = local_midnight(date(2026, 11, 1))
    common = sorted(hour for hour in observed["DK1"].keys() & observed["DE"].keys() if start <= hour < end)
    if not common:
        raise ValueError("No matched observations to calculate wind shares")
    report = {}
    for area in AREAS:
        generation = np.asarray([observed[area][hour] for hour in common])
        onshore, offshore = generation.sum(axis=0)
        report[area] = {"hours": len(common), "expected_hours": (end - start) // HOUR,
                        "onshore_mwh": float(onshore), "offshore_mwh": float(offshore),
                        "offshore_fraction": float(offshore / (onshore + offshore)),
                        "offshore_exceeds_land_hours": int(np.sum(generation[:, 1] > generation[:, 0]))}
    return report


def observed_wind(directory):
    payload = read_json(directory / "wind-observations-source.json")
    return {area: {utc(hour): parts for hour, parts in values.items()} for area, values in payload["series"].items()}


def prepare_run_list(directory):
    query = select(signal_table.c.issued_at).distinct().where(
        signal_table.c.source == "open-meteo", signal_table.c.availability_basis == "run_plus_8h",
        signal_table.c.issued_at >= ARCHIVE_FIRST_RUN, signal_table.c.issued_at < ARCHIVE_END_RUN,
    ).order_by(signal_table.c.issued_at)
    with engine_for(Settings()).connect() as conn:
        runs = conn.execute(query).scalars().all()
    if not runs:
        raise ValueError("Backfill the original weather points first")
    (directory / "wind-study-runs.txt").write_text(
        "".join(f"{utc(run, assume_utc=True):%Y-%m-%dT%H:%M}\n" for run in runs), encoding="utf-8")


def requested_runs(directory):
    return [utc(line, assume_utc=True) for line in
            (directory / "wind-study-runs.txt").read_text(encoding="utf-8-sig").splitlines() if line]


def download_weather_runs(directory, *, runs=None, cache_name="wind-region-archive"):
    cfg = Settings(allow_unauthenticated=True, database_url="sqlite://")
    cache = directory / cache_name
    cache.mkdir(exist_ok=True)
    runs = requested_runs(directory) if runs is None else runs
    coordinates = list(POINTS.values())
    params = {
        "latitude": ",".join(str(lat) for lat, _ in coordinates),
        "longitude": ",".join(str(lon) for _, lon in coordinates),
        "timezone": "GMT", "hourly": "wind_speed_100m", "wind_speed_unit": "ms",
        "models": cfg.weather_model, "forecast_days": 10,
    }
    if cfg.weather_api_key.get_secret_value():
        params["apikey"] = cfg.weather_api_key.get_secret_value()
    with HTTP() as http:
        for index, run in enumerate(runs, start=1):
            path = cache / run.strftime("%Y-%m-%dT%H-%M.json")
            if path.exists():
                continue
            responses = http.get(cfg.weather_archive_url, params={**params, "run": run.strftime("%Y-%m-%dT%H:%M")}).json()
            if not isinstance(responses, list) or len(responses) != len(POINTS):
                raise ValueError(f"Unexpected number of Open-Meteo points for {run}")
            times = responses[0]["hourly"]["time"]
            speeds = {}
            for name, response in zip(POINTS, responses, strict=True):
                hourly = response["hourly"]
                values = hourly["wind_speed_100m"]
                if hourly["time"] != times or len(values) != len(times) or not any(v is not None for v in values):
                    raise ValueError(f"Invalid wind data for {run} {name}")
                speeds[name] = values
            save_json(path, {"issued_at": run, "available_at": run + 8 * HOUR, "model": cfg.weather_model,
                             "points": POINTS, "times": times, "speeds_m_s": speeds})
            if index == 1 or index % 10 == 0 or index == len(runs):
                print(f"Archived wind runs: {index}/{len(runs)}", flush=True)


def register_capacity(workbook):
    # These libraries are only required when recalculating the weights from the original register.
    from openpyxl import load_workbook
    from pyproj import Transformer

    convert = Transformer.from_crs(25832, 4326, always_xy=True)
    register = load_workbook(workbook, read_only=True, data_only=True)
    land, water = WIND_REGIONS["DK1"]
    weights = dict.fromkeys((*land, *water), 0.0)
    missing_coordinate_mw = 0.0
    snapshot = "2026-01-01"
    try:
        for row in register.worksheets[0].iter_rows(min_row=4, max_col=15, values_only=True):
            _, _, connected, disconnected, capacity, *_, category, municipality, _, _, easting, northing = row
            if not connected or connected >= snapshot or (disconnected and disconnected < snapshot) or not capacity:
                continue
            # DK1 covers Jutland, Funen and neighboring islands. The registry does not include bidding zones.
            code = int(municipality.split(" - ", 1)[0]) if municipality and municipality[:3].isdigit() else 0
            if code < 410 or category not in ("LAND", "HAV"):
                continue
            mw = float(capacity.replace(",", ".")) / 1000
            if not easting or not northing:
                missing_coordinate_mw += mw
                continue
            lon, lat = convert.transform(float(easting.replace(",", ".")), float(northing.replace(",", ".")))
            names = land if category == "LAND" else water
            longitude_scale = cos(radians(lat))
            point = min(names, key=lambda name: (lat - POINTS[name][0]) ** 2 +
                        ((lon - POINTS[name][1]) * longitude_scale) ** 2)
            weights[point] += mw
    finally:
        register.close()
    if min(weights.values()) <= 0:
        raise ValueError("Danish register does not contain capacity for all wind regions")
    return {"weights_mw": {name: round(value, 3) for name, value in weights.items()},
            "excluded_missing_coordinate_mw": round(missing_coordinate_mw, 3),
            "capacity_as_of": "2025-12-31", "registry_vintage": "2026-10", "source": SOURCE_URLS["dk1_register"]}


def archive_features(directory, samples, capacities, *, extra_cache=None):
    caches = [directory / "wind-region-archive"]
    if extra_cache is not None:
        caches.append(directory / extra_cache)
    runs = []
    paths = sorted((path for cache in caches for path in cache.glob("*.json")), key=lambda path: path.name)
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Multiple archived wind files for the same model run")
    for path in paths:
        run = read_json(path)
        if run["points"] != {name: list(coord) for name, coord in POINTS.items()}:
            raise ValueError(f"Weather coordinates changed in {path}")
        hours = {utc(stamp, assume_utc=True): index for index, stamp in enumerate(run["times"])}
        issued = utc(run["issued_at"])
        runs.append((issued + 8 * HOUR, hours, run["speeds_m_s"]))
    if not runs:
        raise ValueError("Download archived regional wind runs first")
    available_at = [available for available, _, _ in runs]
    features = {area: [np.full((len(samples), len(points) + 1), np.nan) for points in groups]
                for area, groups in WIND_REGIONS.items()}
    weights = {points: np.asarray([capacities[name] for name in points])
               for groups in WIND_REGIONS.values() for points in groups}
    for i, (_, target, row, _, supported) in enumerate(samples):
        selected = bisect_right(available_at, row[0]) - 1
        if selected < 0 or not supported:
            continue
        _, hours, speeds = runs[selected]
        if target not in hours:
            continue
        index = hours[target]
        for area, groups in WIND_REGIONS.items():
            for kind, names in enumerate(groups):
                values = np.asarray([speeds[name][index] for name in names], dtype=float)
                if np.isfinite(values).all():
                    # Cubic effective wind speed preserves more of the high-wind signal than a simple mean.
                    effective_speed = np.cbrt(np.average(values ** 3, weights=weights[names]))
                    features[area][kind][i] = (*values, effective_speed)
    return features, len(runs)


def crossfit_split(samples, area, observed, geographic):
    delay = LOAD_DELAY[area]
    columns = AREA_COLUMNS[area]
    weather = np.asarray([[row[2][index] for index in columns] for _, _, row, _, _ in samples], dtype=float)
    bases = []
    for kind in range(2):
        lagged = {hour: vector[kind] for hour, vector in observed.items()}
        bases.append([load_profile(lagged, row[0], target, delay) for _, target, row, _, _ in samples])
    matrices = [(np.column_stack((weather, bases[kind])), np.column_stack((weather, bases[kind], geographic[kind])))
                for kind in range(2)]
    estimates = np.full((2, len(samples), 2), np.nan)
    refit = FIRST_STAGE
    while refit <= samples[-1][0]:
        cutoff = datetime.combine(refit, time(14), COPENHAGEN).astimezone(UTC)
        fit = component_labels(samples, observed, cutoff, delay)
        predict = [i for i, (day, _, _, _, supported) in enumerate(samples)
                   if supported and refit <= day < refit + REFIT_DAYS * DAY]
        if predict and len({samples[i][1].date() for i in fit}) >= 14:
            labels = np.asarray([observed[samples[i][1]] for i in fit])
            for kind, pair in enumerate(matrices):
                for variant, matrix in enumerate(pair):
                    model = lgb.train(STAGE_PARAMS, lgb.Dataset(matrix[fit], label=labels[:, kind]), num_boost_round=160)
                    estimates[variant, predict, kind] = np.maximum(0, model.predict(matrix[predict], num_threads=2))
        refit += REFIT_DAYS * DAY
    return estimates


def test_day(day):
    return any(start <= day < start + TEST_DAYS * DAY for start in FOLDS)


def score_components(samples, actual_components, split_observations, original, split, wind_predictions, full_weather):
    matched = [i for i, (day, target, _, _, _) in enumerate(samples)
               if test_day(day) and target in actual_components and np.isfinite(original[i]).all()
               and np.isfinite(split[:, i]).all() and full_weather[i]]
    if not matched:
        raise ValueError("No complete matched regional wind forecasts")
    targets = [samples[i][1] for i in matched]
    actual = np.asarray([actual_components[target] for target in targets])
    observed_split = np.asarray([split_observations[target] for target in targets])
    restload = residual_load(actual)
    leads = [(samples[i][2][1] - 1) // 24 + 1 for i in matched]
    days = np.asarray(leads)
    earlier = np.asarray([day < FOLDS[0] for day, *_ in samples])
    high_cutoff = float(np.nanpercentile(residual_load(original[earlier]), 75))
    high = restload >= high_cutoff
    report = {}
    for variant, estimate in zip(VARIANTS, (original, split[0], split[1]), strict=True):
        forecast = estimate[matched]
        wind_errors = np.abs(forecast[:, 1] - actual[:, 1])
        estimated_restload = residual_load(forecast)
        rest_errors = np.abs(estimated_restload - restload)
        estimated_high = estimated_restload >= high_cutoff
        hits = np.sum(estimated_high & high)
        entry = {
            "wind_mae_mw": float(wind_errors.mean()), "restload_mae_mw": float(rest_errors.mean()),
            "high_restload_recall": float(hits / high.sum()) if high.any() else None,
            "high_restload_precision": float(hits / estimated_high.sum()) if estimated_high.any() else None,
            "by_forecast_day": {str(day): {"rows": int(np.sum(days == day)),
                                            "wind_mae_mw": float(wind_errors[days == day].mean()),
                                            "restload_mae_mw": float(rest_errors[days == day].mean())}
                                for day in range(1, 8) if np.any(days == day)},
        }
        if variant != "original":
            parts = wind_predictions[VARIANTS.index(variant) - 1, matched]
            land, sea = np.abs(parts - observed_split).mean(axis=0)
            entry.update(onshore_mae_mw=float(land), offshore_mae_mw=float(sea))
        report[variant] = entry
    return {"matched_hours": len(matched), "threshold_high_restload_mw": high_cutoff, "variants": report}


def benchmark(directory):
    cache = directory / "wind-region-archive"
    expected = {run.strftime("%Y-%m-%dT%H-%M.json") for run in requested_runs(directory)}
    if expected != {path.name for path in cache.glob("*.json")}:
        raise ValueError("The geographic cache must match the requested set of weather runs")
    reported = observed_wind(directory)
    measured = read_json(directory / "residual-load-observations-source.json")["series"]
    dk1_register = read_json(directory / "wind-dk1-capacity.json")
    capacities = {**dk1_register["weights_mw"], **DE_CAPACITY}
    end = utcnow()
    start = local_midnight(LABEL_START)
    with engine_for(Settings()).connect() as conn:
        book = PriceBook.load(conn, start - 35 * DAY, end, end, AREAS)
        signals = SignalBook.load(conn, start, end, end, training=True)
    print("Preparing historical price and weather features", flush=True)
    samples = read_market(book, signals, {}, end, first_issue=LABEL_START, folds=FOLDS)
    geographic, run_count = archive_features(directory, samples, capacities)
    area_reports = {}
    restloads = {}
    for area in AREAS:
        components = {}
        for stamp, (load, _, solar) in measured[area].items():
            target = utc(stamp)
            if target in reported[area]:
                components[target] = (load, sum(reported[area][target]), solar)
        original, _, _ = crossfit_components(samples, area, components)
        split_wind = crossfit_split(samples, area, reported[area], geographic[area])
        full_weather = np.isfinite(np.column_stack(geographic[area])).all(axis=1)
        split = np.repeat(original[np.newaxis, :, :], 2, axis=0)
        wind_available = np.isfinite(split_wind.sum(axis=-1))
        for variant in range(2):
            split[variant, wind_available[variant], 1] = split_wind[variant, wind_available[variant]].sum(axis=-1)
        area_reports[area] = score_components(samples, components, reported[area], original, split, split_wind,
                                              full_weather & wind_available.all(axis=0))
        # The price model uses the split forecast if any geographic wind input is missing.
        split[1, ~full_weather, 1] = split[0, ~full_weather, 1]
        restloads[area] = np.vstack((residual_load(original), residual_load(split)))
        area_reports[area]["geographic_weather_test_rows"] = sum(
            bool(full_weather[i]) for i, (day, *_) in enumerate(samples) if test_day(day))
        print(f"{area}: {area_reports[area]['matched_hours']} matched test hours", flush=True)
    gases = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    gas_days = sorted(gases)
    gas_by_issue = {origin: gas_at(origin, gases, gas_days) for origin in {item[2][0] for item in samples}}
    groups = {variant: (f"dk1_{variant}_restload_mw", f"de_{variant}_restload_mw") for variant in VARIANTS}
    groups["gas"] = GAS_FEATURES
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    candidates = []
    for i, (day, target, row, _, weather) in enumerate(samples):
        row[2][ttf] = None
        restload = tuple((restloads["DK1"][var, i], restloads["DE"][var, i]) for var in range(len(VARIANTS)))
        candidates.append((day, target, row, (*restload, gas_by_issue[row[0]]), weather))
    price = evaluate(book, candidates, groups=groups, variants={name: (name, "gas") for name in VARIANTS},
                     folds=FOLDS, include_recent=True,
                     blends={f"{name}_blend": (name, "recent_baseline") for name in VARIANTS})
    report = {"mode": "historical_availability_proxy", "sources": SOURCE_URLS,
              "wind_production_january_october": production_share(reported, 1),
              "wind_production_july_october": production_share(reported, 7), "components": area_reports,
              "price": price, "weather_runs": run_count, "wind_point_coordinates": POINTS, "weights_mw": capacities,
              "dk1_register": dk1_register, "assumptions": {
                  "weather_model": "Archived ECMWF IFS runs initialized at least 8 hours before the issue",
                  "settlement_revisions_reconstructed": False,
                  "settlement_delay_days": {area: delay.days for area, delay in LOAD_DELAY.items()},
                  "price_horizon": "168 hours after normally known day-ahead prices",
                  "wind_models": "Original total, split land and sea, and split with regional wind speeds",
                  "gas_price": "Energinet THE daily price, constrained to calendar day D+2 or later",
                  "price_variant_fallback": "Use original component forecast if split estimate is unavailable; "
                                            "use split estimate if geographic weather is incomplete",
              }}
    (directory / "regional-wind-backtest.json").write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download-observations", action="store_true")
    modes.add_argument("--download-weather", action="store_true")
    modes.add_argument("--prepare-run-list", action="store_true")
    modes.add_argument("--derive-dk1-capacity", action="store_true")
    args = parser.parse_args()
    if args.download_observations:
        download_observations(args.directory / "wind-observations-source.json")
        observations = observed_wind(args.directory)
        print(json.dumps({"january_october": production_share(observations, 1),
                          "july_october": production_share(observations, 7)}, indent=2))
    elif args.download_weather:
        download_weather_runs(args.directory)
    elif args.prepare_run_list:
        prepare_run_list(args.directory)
    elif args.derive_dk1_capacity:
        capacity = register_capacity(args.directory / "wind-register-ens.xlsx")
        save_json(args.directory / "wind-dk1-capacity.json", capacity)
        print(json.dumps(capacity, indent=2))
    else:
        benchmark(args.directory)
