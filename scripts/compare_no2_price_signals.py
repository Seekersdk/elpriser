"""Matched DK1 price backtest with NO2 reservoirs and known Skagerrak capacity."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from datetime import UTC, date, datetime, time
import json
from pathlib import Path
from statistics import mean, median
from time import sleep

import numpy as np

from ems.config import Settings
from ems.db import engine_for, jsonable
from ems.features import QUARTER, PriceBook, SignalBook
from ems.sources import HTTP, number
from ems.timebase import COPENHAGEN, DAY, HOUR, hours_between, local_midnight, utc, utcnow
from scripts.compare_load_signals import FIRST_ISSUE, FOLDS, TEST_DAYS, evaluate, read_market
from scripts.compare_no2_hydro_export import read_json


JAO_URL = "https://publicationtool.jao.eu/nordic/api/data/maxBorderFlow"
GROUPS = {
    "reservoir": ("no2_fill_deviation_pp", "no2_fill_change_pp"),
    "capacity": ("skagerrak_import_next_day_min_mw", "skagerrak_import_next_day_mean_mw",
                 "skagerrak_export_next_day_min_mw", "skagerrak_export_next_day_mean_mw"),
}
VARIANTS = {"control": (), "no2_reservoir": ("reservoir",), "skagerrak_capacity": ("capacity",),
            "reservoir_and_capacity": ("reservoir", "capacity")}


def download_capacity(path, *, start=None, end=None):
    start = start or local_midnight(FIRST_ISSUE)
    end = end or local_midnight(FOLDS[-1] + (TEST_DAYS + 1) * DAY)
    records = {}
    with HTTP() as http:
        while start < end:
            stop = min(end, start + 2 * DAY)
            response = http.get(JAO_URL, params={"skip": 0, "take": 225,
                                                "fromUtc": start.isoformat(), "toUtc": stop.isoformat()}).json()
            if response.get("rejected") or len(response["data"]) >= 225:
                raise ValueError(f"JAO rejected or truncated capacity data on {start.date()}")
            for row in response["data"]:
                key = row["dateTimeUtc"], row["lastModifiedOn"]
                records[key] = [*key, row.get("border_NO2_DK1"), row.get("border_DK1_NO2")]
            if not response["data"]:
                print(f"JAO empty on {start.date()}–{stop.date()}", flush=True)
            elif start.month != stop.month:
                print(f"JAO through {stop.date()}: {len(records)} intervals", flush=True)
            start = stop
            sleep(.25)
    if not records:
        raise ValueError("JAO returned no capacity history")
    path.write_text(json.dumps({"retrieved_at": utcnow().isoformat(), "records": list(records.values())}),
                    encoding="utf-8")


def reservoir_versions(rows):
    normals = defaultdict(list)
    for row in rows:
        if 2001 <= row["iso_aar"] <= 2020:
            normals[row["iso_uke"]].append(row["fyllingsgrad"])
    medians = {week: median(fills) for week, fills in normals.items()}
    versions = []
    previous = None
    for row in sorted(rows, key=lambda record: record["dato_Id"]):
        sunday = date.fromisoformat(row["dato_Id"])
        # Use the scheduled publication announced on the preceding report when it is present.
        planned = None
        if previous and previous.get("neste_Publiseringsdato", "0001").startswith(str(sunday.year)):
            planned = datetime.fromisoformat(previous["neste_Publiseringsdato"]).replace(tzinfo=COPENHAGEN)
        fallback = local_midnight(sunday + 4 * DAY)
        if planned and 1 <= (planned.date() - sunday).days <= 7:
            available = max(fallback, utc(planned))
        else:
            available = fallback
        if row["iso_uke"] in medians:
            versions.append((available, (100 * (row["fyllingsgrad"] - medians[row["iso_uke"]]),
                                         100 * row["endring_fyllingsgrad"])))
        previous = row
    return sorted(versions)


def reservoir_at(versions, dates, origin):
    index = bisect_right(dates, origin) - 1
    if index < 0 or origin - dates[index] > 14 * DAY:
        return (np.nan,) * len(GROUPS["reservoir"])
    return versions[index][1]


def capacity_versions(records):
    by_time = defaultdict(list)
    for valid, modified, imports, exports in records:
        if modified is None or number(imports) is None or number(exports) is None:
            continue
        # JAO omits the timezone in lastModifiedOn. Treat the clock as UTC, the later
        # cutoff compared with a Central European interpretation of the same time.
        by_time[utc(valid)].append((utc(modified, assume_utc=True), float(imports), float(exports)))
    return by_time


def capacity_at(by_time, origin):
    day = origin.astimezone(COPENHAGEN).date() + DAY
    start, end = local_midnight(day), local_midnight(day + DAY)
    # Native 60-minute periods were standard before the 15-minute market change.
    step = QUARTER if day >= date(2025, 10, 1) else HOUR
    rows = []
    for hour in hours_between(start, end):
        for offset in range(HOUR // step):
            candidates = [row for row in by_time.get(hour + offset * step, ()) if row[0] <= origin]
            if not candidates:
                return (np.nan,) * len(GROUPS["capacity"])
            rows.append(max(candidates, key=lambda row: row[0]))
    imports, exports = zip(*[row[1:] for row in rows], strict=True)
    return min(imports), mean(imports), min(exports), mean(exports)


def benchmark(directory, *, reservoir_only=False):
    end = utcnow()
    start = local_midnight(FIRST_ISSUE)
    engine = engine_for(Settings())
    with engine.connect() as conn:
        prices = PriceBook.load(conn, start - 35 * DAY, end, end, ("DK1", "DE"))
        signals = SignalBook.load(conn, start, end, end, training=True)
    rows = read_market(prices, signals, {}, end)
    versions = reservoir_versions(read_json(directory / "no2-reservoirs-source.json"))
    dates = [row[0] for row in versions]
    groups = {"reservoir": GROUPS["reservoir"]} if reservoir_only else GROUPS
    variants = {name: fields for name, fields in VARIANTS.items()
                if not reservoir_only or "capacity" not in fields}
    by_time = {} if reservoir_only else capacity_versions(read_json(directory / "skagerrak-jao-source.json")["records"])
    origin_values = {}
    samples = []
    for day, target, row, _, has_weather in rows:
        if day not in origin_values:
            origin = row[0]
            reservoir = (reservoir_at(versions, dates, origin),)
            origin_values[day] = reservoir if reservoir_only else (*reservoir, capacity_at(by_time, origin))
        samples.append((day, target, row, origin_values[day], has_weather))
    if not reservoir_only and not any(np.isfinite(values[1]).all() for values in origin_values.values()):
        raise ValueError("No complete Skagerrak delivery day was known at the issue cutoffs")

    print(f"Matched {len(samples)} hourly rows; calculating holdouts", flush=True)
    report = evaluate(prices, samples, groups=groups, variants=variants)
    report["feature_test_coverage"] = report.pop("load_feature_test_coverage")
    report.update(
        assumptions={
            "origin": "14:00 Europe/Copenhagen",
            "forecast_hours": 168,
            "anchor": "midnight after tomorrow, typical availability; official prices excluded",
            "reservoir_release": "Thursday 00:00 or later scheduled publication; original vintages unverified",
            "reservoir_normal": "median in same ISO week 2001–2020",
            "capacity": "JAO MaxBflow for the next local day, lastModifiedOn conservatively interpreted as UTC",
            "capacity_for_unknown_delivery_hours": False,
        },
        capacity_days_downloaded=len({hour.astimezone(COPENHAGEN).date() for hour in by_time}),
        capacity_origin_coverage=(sum(np.isfinite(values[1]).all().item() for values in origin_values.values())
                                  / len(origin_values)) if not reservoir_only else None,
    )
    output = directory / ("no2-reservoir-price-backtest.json" if reservoir_only else "no2-skagerrak-price-backtest.json")
    output.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--download-capacity", action="store_true")
    parser.add_argument("--reservoir-only", action="store_true")
    args = parser.parse_args()
    if args.download_capacity:
        download_capacity(args.directory / "skagerrak-jao-source.json")
    else:
        benchmark(args.directory, reservoir_only=args.reservoir_only)
