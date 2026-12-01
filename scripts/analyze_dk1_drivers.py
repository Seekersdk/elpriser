"""Relate realized DK1 spot prices to contemporaneous market and weather drivers."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
from pathlib import Path
import re
from time import sleep

import lightgbm as lgb
import numpy as np

from ems.config import Settings
from ems.db import engine_for, jsonable
from ems.features import PriceBook
from ems.germany import thermal_degree_hours
from ems.market_calendar import CALENDAR_FEATURES, calendar_features
from ems.sources import HTTP, SourceError, number
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc, utcnow
from ems.weather_time import PRECEDING_HOUR
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_no2_price_signals import JAO_URL
from scripts.compare_residual_load import EDS_COLUMNS, gas_series

START = date(2025, 11, 1)
END = date(2026, 11, 1)
EDS = "https://api.energidataservice.dk/dataset"
GERMAN_POWER = "https://api.energy-charts.info/v2/public_power"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
VIKING_REMIT_URL = "https://data.elexon.co.uk/bmrs/api/v1/remit"
WEATHER_POINTS = {"dk_land": (56.2, 9.1), "dk_sea": (55.64, 7.72),
                  "de_north": (53.6, 9.9), "de_west": (51.45, 7.01)}
WEATHER_FIELDS = ("temperature_2m", "wind_speed_100m", "shortwave_radiation", "precipitation")
EXCHANGES = {"skagerrak": "ExchangeNO_MWh", "konti_skan": "ExchangeSE_MWh",
             "germany_border": "ExchangeGE_MWh", "cobra": "ExchangeNL_MWh",
             "viking": "ExchangeGB_MWh", "great_belt": "ExchangeGreatBelt_MWh"}
JAO_ZONES = {"skagerrak": "NO2", "konti_skan": "SE3", "germany_border": "DE", "cobra": "NL", "great_belt": "DK2"}
JAO_FIELDS = {field: key for name, zone in JAO_ZONES.items() for field, key in (
    (f"{name}_import_limit_mw", f"border_{zone}_DK1"), (f"{name}_export_limit_mw", f"border_DK1_{zone}"),
)}
DK_POWER_FIELDS = ("dk_load_mw", "dk_wind_land_mw", "dk_wind_sea_mw", "dk_wind_mw", "dk_solar_mw")
DE_POWER_FIELDS = ("de_load_mw", "de_wind_land_mw", "de_wind_sea_mw", "de_wind_mw", "de_solar_mw")
CALENDAR = ("hour", "weekday", "month", *CALENDAR_FEATURES)
WEATHER = (*[f"{point}_{field}" for point in WEATHER_POINTS for field in WEATHER_FIELDS],
           "dk_heating_degree", "dk_cooling_degree", "de_heating_degree", "de_cooling_degree")
GROUPS = {
    "weather": WEATHER,
    "wind": ("dk_wind_land_mw", "dk_wind_sea_mw", "de_wind_land_mw", "de_wind_sea_mw"),
    "solar": ("dk_solar_mw", "de_solar_mw"),
    "demand": ("dk_load_mw", "de_load_mw"),
    "gas": ("the_gas_eur_mwh",),
}


def save(path, records):
    path.write_text(json.dumps(jsonable(records), allow_nan=False) + "\n", encoding="utf-8")


def periods(first, last, days=28):
    while first < last:
        stop = min(first + days * DAY, last)
        yield first, stop
        first = stop


def eds_params(start, end, columns, areas):
    return {"start": start.isoformat(), "end": end.isoformat(), "limit": 0,
            "columns": ",".join(columns), "filter": json.dumps({"PriceArea": areas})}


def hourly_values(by_hour, expected):
    return {hour.isoformat(): np.asarray(list(points.values()), dtype=float).mean(axis=0).tolist()
            for hour, points in by_hour.items() if len(points) == expected}


def spot_prices():
    by_hour = defaultdict(dict)
    params = eds_params(START, END, ("TimeUTC", "DayAheadPriceEUR"), ["DK1"])
    params.update(limit=40000, sort="TimeUTC")
    with HTTP() as http:
        for row in http.get(f"{EDS}/DayAheadPrices", params=params).json()["records"]:
            stamp = utc(row["TimeUTC"], assume_utc=True)
            value = number(row["DayAheadPriceEUR"])
            if value is not None:
                by_hour[floor_hour(stamp)][stamp] = value
    return hourly_values(by_hour, 4)


def spot_from_archive(directory):
    start, end = local_midnight(START), local_midnight(END)
    now = utcnow()
    with engine_for(Settings()).connect() as conn:
        book = PriceBook.load(conn, start, end, now, ("DK1",))
    series = {}
    for stamp in hours_between(start, end):
        quote = book.hour("DK1", stamp, now)
        if quote is not None and quote.eur is not None:
            series[stamp.isoformat()] = quote.eur
    if len(series) != (end - start) // HOUR:
        raise ValueError("Incomplete archived DK1 spot prices")
    cache = directory / "dk1-driver-sources"
    cache.mkdir(parents=True, exist_ok=True)
    save(cache / "spot.json", {"retrieved_at": now, "source": "Energinet DayAheadPrices via local archive", "series": series})
    print(f"Archived official DK1 prices: {len(series)} hours", flush=True)


def danish_power():
    columns = ("HourUTC", *EDS_COLUMNS, *EXCHANGES.values())
    params = eds_params(START, END, columns, ["DK1"])
    params.update(limit=10000, sort="HourUTC")
    with HTTP() as http:
        for attempt in range(3):
            try:
                rows = http.get(f"{EDS}/ProductionConsumptionSettlement", params=params).json()["records"]
                break
            except SourceError as error:
                retry = re.search(r"HTTP 429; retry after (\d+) s", str(error))
                if not retry or attempt == 2 or int(retry[1]) > 600:
                    raise
                delay = int(retry[1]) + 3
                print(f"Energinet's requested wait: {delay} seconds before the next request", flush=True)
                sleep(delay)
    return {utc(row["HourUTC"], assume_utc=True).isoformat(): [number(row[column]) for column in columns[1:]]
            for row in rows}


def german_power():
    result = {}
    columns = ("load", "wind_onshore", "wind_offshore", "solar", "fossil_gas")
    start = local_midnight(START).date()
    with HTTP() as http:
        for first, end in periods(start, END, 93):
            payload = http.get(GERMAN_POWER, params={"country": "de", "start": first, "end": end}).json()
            step = payload["interval_minutes"]
            if payload["unit"] != "MW" or step not in (15, 30, 60):
                raise ValueError("Unexpected Energy-Charts unit or interval length")
            by_hour = defaultdict(dict)
            for row in payload["data"]:
                target = utc(row["timestamp"])
                values = [number(row["values"].get(column)) for column in columns]
                if all(value is not None for value in values):
                    by_hour[floor_hour(target)][target] = values
            result.update(hourly_values(by_hour, 60 // step))
    return result


def historical_weather():
    params = {"latitude": ",".join(str(lat) for lat, _ in WEATHER_POINTS.values()),
              "longitude": ",".join(str(lon) for _, lon in WEATHER_POINTS.values()),
              "start_date": local_midnight(START).date(), "end_date": END,
              "models": "era5", "cell_selection": "nearest", "timezone": "GMT", "wind_speed_unit": "ms",
              "hourly": ",".join(WEATHER_FIELDS)}
    with HTTP() as http:
        pages = http.get(WEATHER_URL, params=params).json()
    if len(pages) != len(WEATHER_POINTS):
        raise ValueError("Unexpected number of weather series")
    times = pages[0]["hourly"]["time"]
    series = []
    for page in pages:
        hourly = page["hourly"]
        if hourly["time"] != times:
            raise ValueError("Misaligned weather series")
        series.extend(hourly[name] for name in WEATHER_FIELDS)
    return {utc(stamp, assume_utc=True).isoformat(): values for stamp, values in zip(times, zip(*series, strict=True), strict=True)}


def fetch_jao_week(start, end):
    values = {}
    with HTTP() as http:
        for first, until in periods(start, end, 2):
            response = http.get(JAO_URL, params={"skip": 0, "take": 225, "fromUtc": first.isoformat(),
                                                "toUtc": until.isoformat()}).json()
            if response.get("rejected") or len(response["data"]) >= 225:
                raise ValueError(f"JAO capacity query truncated or rejected on {first}")
            for row in response["data"]:
                target = utc(row["dateTimeUtc"], assume_utc=True)
                version = utc(row["lastModifiedOn"], assume_utc=True)
                previous = values.get(target)
                if previous is None or version > previous[0]:
                    values[target] = (version, tuple(number(row.get(key)) for key in JAO_FIELDS.values()))
            sleep(.25)
    return values


def download_jao(directory):
    cache = directory / "dk1-driver-sources"
    cache.mkdir(parents=True, exist_ok=True)
    first = local_midnight(START)
    end = local_midnight(END)
    intervals = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(fetch_jao_week, start, until) for start, until in periods(first, end, 8)]
        for i, task in enumerate(as_completed(tasks), start=1):
            for target, record in task.result().items():
                if target not in intervals or record[0] > intervals[target][0]:
                    intervals[target] = record
            if i % 10 == 0 or i == len(tasks):
                print(f"JAO capacity: {i}/{len(tasks)} date batches", flush=True)
    by_hour = defaultdict(dict)
    for target, (_, values) in intervals.items():
        if first <= target < end:
            by_hour[floor_hour(target)][target] = values
    series = {}
    for hour, points in by_hour.items():
        if len(points) == 4:
            series[hour.isoformat()] = [min(column) if all(value is not None for value in column) else None
                                        for column in zip(*points.values(), strict=True)]
    if len(series) < 24 * 300:
        raise ValueError(f"Only {len(series)} JAO capacity hours available")
    save(cache / "capacity.json", {"retrieved_at": utcnow(), "series": series})


def viking_list(bounds):
    start, end = bounds
    with HTTP() as http:
        return http.get(f"{VIKING_REMIT_URL}/list/by-publish", params={
            "from": f"{start}T00:00Z", "to": f"{end}T00:00Z", "participantId": "NGVLL", "latestRevisionOnly": "true",
        }).json()["data"]


def download_viking(directory):
    cache = directory / "dk1-driver-sources"
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        ids = {row["id"] for batch in pool.map(viking_list, periods(START - 30 * DAY, END, 6)) for row in batch}
    with HTTP() as http:
        payloads = [http.get(f"{VIKING_REMIT_URL}/{ident}").json() for ident in sorted(ids)]
    save(cache / "viking-remit-raw.json", {"retrieved_at": utcnow(), "messages": payloads})
    print(f"Viking Link: {len(ids)} notices", flush=True)


def cache_source(directory, name, fetch):
    cache = directory / "dk1-driver-sources"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.json"
    if path.exists():
        return
    series = fetch()
    if len(series) < 24 * 350:
        raise ValueError(f"{name} has only {len(series)} source hours")
    save(path, {"retrieved_at": utcnow(), "series": series})
    print(f"{name}: {len(series)} source hours", flush=True)


def download(directory):
    def energy_data_service():
        cache_source(directory, "dk_power", danish_power)
        cache_source(directory, "spot", spot_prices)

    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(energy_data_service): "Energinet",
                   pool.submit(cache_source, directory, "de_power", german_power): "Fraunhofer",
                   pool.submit(cache_source, directory, "weather", historical_weather): "Open-Meteo"}
        for task in as_completed(pending):
            try:
                task.result()
            except Exception as error:
                errors.append(f"{pending[task]}: {error}")
    if errors:
        raise RuntimeError("; ".join(errors))


def load_series(cache, name):
    return {utc(stamp): values for stamp, values in read_json(cache / f"{name}.json")["series"].items()}


def complete_sum(parts):
    return sum(parts) if all(value is not None for value in parts) else None


def delivery_weather(raw, start):
    """The ERA5 cache retains Open-Meteo's original UTC stamps for every point."""
    empty = (None,) * (len(WEATHER_POINTS) * len(WEATHER_FIELDS))
    current, following = raw.get(start, empty), raw.get(start + HOUR, empty)
    return [following[i] if field in PRECEDING_HOUR else current[i]
            for i, field in enumerate(WEATHER_FIELDS * len(WEATHER_POINTS))]


def annual_panel(directory):
    cache = directory / "dk1-driver-sources"
    spot, dk, de, weather = (load_series(cache, name) for name in ("spot", "dk_power", "de_power", "weather"))
    capacity = load_series(cache, "capacity") if (cache / "capacity.json").exists() else {}
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    stamps = list(hours_between(local_midnight(START), local_midnight(END)))
    rows = []
    for stamp in stamps:
        local = stamp.astimezone(COPENHAGEN)
        dk_raw = dk.get(stamp, [None] * (len(EDS_COLUMNS) + len(EXCHANGES)))
        dk_load, dk_land, dk_sea, dk_wind, dk_solar = (dk_raw[0], complete_sum(dk_raw[1:3]),
            complete_sum(dk_raw[3:5]), complete_sum(dk_raw[1:5]), complete_sum(dk_raw[5:9]))
        de_load, de_land, de_sea, de_solar, de_gas = de.get(stamp, (None,) * 5)
        de_wind = complete_sum((de_land, de_sea))
        weather_values = delivery_weather(weather, stamp)
        gas_day = local.date() if local.hour >= 6 else local.date() - DAY
        rows.append({
            "price_eur_mwh": spot.get(stamp), "hour": local.hour, "weekday": local.weekday(), "month": local.month,
            **dict(zip(CALENDAR_FEATURES, calendar_features(stamp), strict=True)),
            **dict(zip(DK_POWER_FIELDS, (dk_load, dk_land, dk_sea, dk_wind, dk_solar), strict=True)),
            **dict(zip(DE_POWER_FIELDS, (de_load, de_land, de_sea, de_wind, de_solar), strict=True)),
            "dk_restload_mw": dk_load - dk_wind - dk_solar if None not in (dk_load, dk_wind, dk_solar) else None,
            "de_restload_mw": de_load - de_wind - de_solar if None not in (de_load, de_wind, de_solar) else None,
            "the_gas_eur_mwh": gas.get(gas_day), "de_fossil_gas_mw": de_gas,
            **dict(zip(WEATHER, (*weather_values, *thermal_degree_hours(weather_values[0]),
                                *thermal_degree_hours(weather_values[2 * len(WEATHER_FIELDS)])), strict=True)),
            **dict(zip(EXCHANGES, dk_raw[len(EDS_COLUMNS):], strict=True)),
            **dict(zip(JAO_FIELDS, capacity.get(stamp, [None] * len(JAO_FIELDS)), strict=True)),
        })
    return stamps, rows


def rank(values):
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    midpoints = np.cumsum(counts) - (counts - 1) / 2
    return midpoints[indices]


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def calendar_cells(stamps):
    cells = defaultdict(list)
    for i, stamp in enumerate(stamps):
        local = stamp.astimezone(COPENHAGEN)
        calendar = calendar_features(stamp)
        cells[(local.month, local.hour, local.weekday() >= 5, bool(calendar[1] or calendar[6]))].append(i)
    return cells.values()


def remove_calendar(values, cells):
    adjusted = np.full(len(values), np.nan)
    for cell in cells:
        indexes = np.asarray(cell)
        indexes = indexes[np.isfinite(values[indexes])]
        if len(indexes) >= 4:
            adjusted[indexes] = values[indexes] - values[indexes].mean()
    return adjusted


def relationship(x, price, adjusted_price, cells):
    valid = np.isfinite(x) & np.isfinite(price)
    result = {"hours": int(valid.sum()), "rank_correlation": pearson(rank(x[valid]), rank(price[valid]))}
    adjusted = remove_calendar(np.where(valid, x, np.nan), cells)
    common = np.isfinite(adjusted) & np.isfinite(adjusted_price) & valid
    result.update(adjusted_hours=int(common.sum()),
                  calendar_adjusted_correlation=pearson(rank(adjusted[common]), rank(adjusted_price[common])))
    if common.sum() > 100 and np.ptp(x[valid]) > 0:
        first, third = np.percentile(x[common], (25, 75))
        if first < third:
            low, high = common & (x <= first), common & (x >= third)
            result.update(lower_quartile_max=float(first), upper_quartile_min=float(third),
                          calendar_adjusted_price_difference_eur_mwh=float(
                              adjusted_price[high].mean() - adjusted_price[low].mean()),
                          lower_quartile_median_price=float(np.median(price[low])),
                          upper_quartile_median_price=float(np.median(price[high])))
    return result


def price_group(price, adjusted_price, mask):
    mask &= np.isfinite(price) & np.isfinite(adjusted_price)
    if not mask.any():
        return {"hours": 0}
    return {"hours": int(mask.sum()), "median_eur_mwh": float(np.median(price[mask])),
            "calendar_adjusted_mean_eur_mwh": float(adjusted_price[mask].mean()),
            "negative_fraction": float(np.mean(price[mask] < 0)),
            "above_150_eur_mwh_fraction": float(np.mean(price[mask] > 150))}


def combined_drivers(stamps, columns, price, adjusted_price):
    dk, de, gas = (columns[name] for name in ("dk_restload_mw", "de_restload_mw", "the_gas_eur_mwh"))
    overlapping = np.isfinite(dk) & np.isfinite(de) & np.isfinite(adjusted_price)
    if overlapping.sum() < 100:
        return {}
    dk_cut = np.percentile(dk[overlapping], [25, 75])
    de_cut = np.percentile(de[overlapping], [25, 75])
    month = np.asarray([stamp.astimezone(COPENHAGEN).month for stamp in stamps])
    low_gas, high_gas = np.zeros(len(stamps), dtype=bool), np.zeros(len(stamps), dtype=bool)
    for m in range(1, 13):
        local = (month == m) & np.isfinite(gas)
        if local.any():
            low, high = np.percentile(gas[local], [25, 75])
            if low < high:
                low_gas |= local & (gas <= low)
                high_gas |= local & (gas >= high)
    dk_levels = {"dk_low": dk <= dk_cut[0], "dk_high": dk >= dk_cut[1]}
    de_levels = {"de_low": de <= de_cut[0], "de_high": de >= de_cut[1]}
    return {"dk1_restload_quartile_mw": dk_cut.tolist(), "de_restload_quartile_mw": de_cut.tolist(),
            "restload_combinations": {f"{a}_{b}": price_group(price, adjusted_price, dk_mask & de_mask & overlapping)
                                      for a, dk_mask in dk_levels.items() for b, de_mask in de_levels.items()},
            "gas_by_german_restload": {f"{level}_{name}": price_group(price, adjusted_price, mask & gas_mask & overlapping)
                                       for level, mask in de_levels.items()
                                       for name, gas_mask in (("low_gas", low_gas), ("high_gas", high_gas))}}


def calendar_comparison(columns, price):
    public_holiday = (columns["dk_public_holiday"] == 1) | (columns["de_public_holiday"] == 1)
    weekend = columns["weekday"] >= 5
    reference = ~weekend & ~public_holiday & np.isfinite(price)
    other = {"weekends_without_holidays": weekend & ~public_holiday,
             "weekday_public_holidays": ~weekend & public_holiday}
    by_month_hour = defaultdict(list)
    for i in np.flatnonzero(reference):
        by_month_hour[(columns["month"][i], columns["hour"][i])].append(price[i])
    average = {key: np.mean(values) for key, values in by_month_hour.items()}
    adjusted = np.asarray([actual - average.get((month, hour), np.nan)
                           for actual, month, hour in zip(price, columns["month"], columns["hour"], strict=True)])
    return {name: price_group(price, adjusted, mask) for name, mask in other.items()}


def capacity_comparison(columns, price, adjusted_price):
    result = {}
    for field in JAO_FIELDS:
        series = columns[field]
        present = np.isfinite(series)
        if not present.any():
            continue
        normal = float(np.percentile(series[present], 95))
        if normal <= 0:
            continue
        result[field] = {"reference_p95_mw": normal, "coverage_hours": int(present.sum()),
                         "at_or_below_10pct": price_group(price, adjusted_price, present & (series <= normal * .1)),
                         "at_or_above_90pct": price_group(price, adjusted_price, present & (series >= normal * .9))}
    return result


def viking_outage_comparison(directory, stamps, price, adjusted_price):
    source = directory / "dk1-driver-sources" / "viking-remit-raw.json"
    if not source.exists():
        return {"state": "source_missing"}
    revisions = {}
    for payload in read_json(source)["messages"]:
        for event in payload["data"]:
            key = event["mrid"]
            if key not in revisions or event["revisionNumber"] > revisions[key]["revisionNumber"]:
                revisions[key] = event
    masks = {"planned": np.zeros(len(stamps), dtype=bool), "unplanned": np.zeros(len(stamps), dtype=bool),
             "zero_capacity": np.zeros(len(stamps), dtype=bool)}
    retained = []
    for event in revisions.values():
        kind = event.get("unavailabilityType", "").lower()
        if (kind not in ("planned", "unplanned") or event.get("eventStatus") not in ("Active", "Inactive")
                or event.get("assetId") not in ("I_IED-VKL1", "I_IEG-VKL1")):
            continue
        start, end = (utc(event[key]) for key in ("eventStartTime", "eventEndTime"))
        if start >= local_midnight(END) or end <= local_midnight(START):
            continue
        retained.append({"id": event["id"], "type": kind, "start": start, "end": end, "asset_id": event["assetId"]})
        profile = event.get("outageProfile") or [{"startTime": start, "endTime": end, "capacity": event["availableCapacity"]}]
        for segment in profile:
            start, end = utc(segment["startTime"]), utc(segment["endTime"])
            if segment["capacity"] < event["normalCapacity"]:
                affected = np.asarray([stamp < end and start < stamp + HOUR for stamp in stamps])
                masks[kind] |= affected
                if segment["capacity"] == 0:
                    masks["zero_capacity"] |= affected
    return {"state": "remit_found" if retained else "no_matching_notices", "directional_notices": retained,
            "affected_hours": {name: int(mask.sum()) for name, mask in masks.items()},
            "calendar_comparison": {name: price_group(price, adjusted_price, mask.copy()) for name, mask in masks.items()}}


def assess_models(stamps, columns, price, extra_groups):
    # Use realized values strictly for a historical explanation exercise.
    groups = {**GROUPS, **extra_groups}
    all_groups = tuple(groups)
    variants = {"calendar": (), "calendar_weather": ("weather",), "all": all_groups}
    variants["without_special_calendar"] = all_groups
    variants["wind_solar_demand"] = ("wind", "solar", "demand")
    variants["restload_only"] = ("restload",)
    variants["dk1_restload_only"] = ("dk1_restload",)
    variants["de_restload_only"] = ("de_restload",)
    variants["restload_and_gas"] = ("restload", "gas")
    variants["restload_gas_and_weather"] = ("restload", "gas", "weather")
    if "capacity" in extra_groups:
        variants["restload_gas_and_capacity"] = ("restload", "gas", "capacity")
    groups["restload"] = ("dk_restload_mw", "de_restload_mw")
    groups["dk1_restload"] = ("dk_restload_mw",)
    groups["de_restload"] = ("de_restload_mw",)
    variants.update({f"without_{group}": tuple(other for other in all_groups if other != group) for group in all_groups})
    outcomes = {name: [] for name in variants}
    months = np.asarray([stamp.astimezone(COPENHAGEN).year * 12 + stamp.astimezone(COPENHAGEN).month for stamp in stamps])
    valid = np.isfinite(price)
    params = dict(objective="regression_l1", learning_rate=.07, num_leaves=24, min_data_in_leaf=65,
                  num_threads=2, seed=17, deterministic=True, force_col_wise=True, verbosity=-1)
    for month in sorted(set(months))[6:]:
        train, test = (months < month) & valid, (months == month) & valid
        first_day = stamps[np.flatnonzero(test)[0]].astimezone(COPENHAGEN).strftime("%Y-%m")
        for name, selected in variants.items():
            calendar = CALENDAR[:3] if name == "without_special_calendar" else CALENDAR
            fields = (*calendar, *(feature for group in selected for feature in groups[group]))
            matrix = np.column_stack([columns[feature] for feature in fields])
            model = lgb.train(params, lgb.Dataset(matrix[train], label=price[train]), num_boost_round=160)
            abs_error = np.abs(model.predict(matrix[test], num_threads=2) - price[test])
            outcomes[name].append({"month": first_day, "hours": int(test.sum()), "mae_eur_mwh": float(abs_error.mean())})
        print(f"Actual-driver models finished {first_day}", flush=True)
    result = {name: {"months": months, "mae_eur_mwh": sum(row["mae_eur_mwh"] * row["hours"] for row in months)
                     / sum(row["hours"] for row in months)} for name, months in outcomes.items()}
    full_mae = result["all"]["mae_eur_mwh"]
    for group in (*all_groups, "special_calendar"):
        comparison = result[f"without_{group}"]
        comparison["added_error_when_removed_eur_mwh"] = comparison["mae_eur_mwh"] - full_mae
    return result


def benchmark(directory):
    stamps, rows = annual_panel(directory)
    columns = {name: np.asarray([row[name] for row in rows], dtype=float) for name in rows[0]}
    price = columns.pop("price_eur_mwh")
    if np.isfinite(price).sum() < 24 * 355:
        raise ValueError("Insufficient hourly DK1 prices to analyze a year")
    cells = calendar_cells(stamps)
    adjusted_price = remove_calendar(price, cells)
    relationships = {name: relationship(series, price, adjusted_price, cells) for name, series in columns.items()
                     if name not in CALENDAR}
    extra_groups = {"flows": tuple(EXCHANGES)}
    if any(np.isfinite(columns[feature]).any() for feature in JAO_FIELDS):
        extra_groups["capacity"] = tuple(JAO_FIELDS)
    result = {
        "mode": "realized_driver_analysis", "from_local_date": START, "to_local_date_exclusive": END,
        "expected_hours": len(stamps), "price_hours": int(np.isfinite(price).sum()),
        "missing_by_feature": {name: int(np.sum(~np.isfinite(series))) for name, series in columns.items()},
        "relationships": relationships, "realized_model_comparison": assess_models(stamps, columns, price, extra_groups),
        "calendar_comparison": calendar_comparison(columns, price),
        "combined_drivers": combined_drivers(stamps, columns, price, adjusted_price),
        "cable_limit_comparison": capacity_comparison(columns, price, adjusted_price),
        "viking_link_remit": viking_outage_comparison(directory, stamps, price, adjusted_price),
        "assumptions": {"calendar_adjustment": "Local month × hour × weekday/weekend × holiday, minimum 4 hours",
                        "gas_price": "THE gas day starting at 06:00 Europe/Copenhagen",
                        "display": "Hourly mean of four official quarter-hour spot prices",
                        "weather": "ERA5 reanalysis; actual rather than archived weather forecast",
                        "market_flows": "Realized exchange observed after the spot auction",
                        "capacity": "Latest published JAO directional limits, minimum within the delivery hour",
                        "viking_link": "Latest Elexon operator notices with overlap at any time within the hour; "
                                       "planned and unplanned restrictions are descriptive, outside the model"},
    }
    save(directory / "dk1-annual-driver-analysis.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download", action="store_true")
    modes.add_argument("--download-capacity", action="store_true")
    modes.add_argument("--download-viking", action="store_true")
    modes.add_argument("--download-dk-power", action="store_true")
    modes.add_argument("--read-spot-db", action="store_true")
    options = parser.parse_args()
    if options.download:
        download(options.directory)
    elif options.download_capacity:
        download_jao(options.directory)
    elif options.download_viking:
        download_viking(options.directory)
    elif options.download_dk_power:
        cache_source(options.directory, "dk_power", danish_power)
    elif options.read_spot_db:
        spot_from_archive(options.directory)
    else:
        benchmark(options.directory)
