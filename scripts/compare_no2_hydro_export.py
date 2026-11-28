"""Compare NO2 water resources and production with metered power flow to DK1."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import date
import json
from pathlib import Path
from statistics import mean, median
from time import sleep

import numpy as np

from ems.sources import HTTP, number
from ems.timebase import DAY, hours_between, local_midnight, utc


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def download_hydro(path, start, end):
    url = "https://api.elhub.no/energy-data/v0/price-areas/NO2"
    hydro = {}
    with HTTP() as http:
        while start < end:
            stop = min(start + 28 * DAY, end)
            payload = http.get(url, params={
                "dataset": "PRODUCTION_PER_GROUP_MBA_HOUR",
                "startDate": start.isoformat(), "endDate": stop.isoformat(),
            }).json()
            for result in payload["data"]:
                for row in result["attributes"]["productionPerGroupMbaHour"]:
                    value = number(row["quantityKwh"])
                    if row["productionGroup"] == "hydro" and value is not None:
                        hydro[utc(row["startTime"]).isoformat()] = value / 1000
            if start.month % 3 == 1:
                print(f"Elhub through {stop}: {len(hydro)} hydro hours", flush=True)
            start = stop
            sleep(.3)
    path.write_text(json.dumps(hydro, sort_keys=True), encoding="utf-8")


def complete_week(series, monday):
    times = hours_between(local_midnight(monday), local_midnight(monday + 7 * DAY))
    values = [series.get(hour) for hour in times]
    return values if all(value is not None for value in values) else []


def weekly_rows(reservoirs, exchange, hydro):
    by_sunday = {date.fromisoformat(row["dato_Id"]): row for row in reservoirs}
    past_fills = defaultdict(list)
    for day, row in by_sunday.items():
        if 2001 <= day.isocalendar().year <= 2020:
            past_fills[row["iso_uke"]].append(row["fyllingsgrad"])
    normal = {week: median(values) for week, values in past_fills.items()}
    for sunday, row in sorted(by_sunday.items()):
        # NVE usually publishes Sunday's snapshot on Wednesday. Start on the next Monday.
        target = sunday + 8 * DAY
        future_exchange = complete_week(exchange, target)
        if not future_exchange or row["iso_uke"] not in normal:
            continue
        completed_monday = sunday - 6 * DAY
        past_hydro = complete_week(hydro, completed_monday)
        target_hydro = complete_week(hydro, target)
        previous = by_sunday.get(sunday - 7 * DAY)
        storage_change = (row["fylling_TWh"] - previous["fylling_TWh"]) * 1000 if previous else None
        yield {
            "nve_week_end": sunday.isoformat(),
            "exchange_week_start": target.isoformat(),
            "reservoir_pct": 100 * row["fyllingsgrad"],
            "reservoir_anomaly_pp": 100 * (row["fyllingsgrad"] - normal[row["iso_uke"]]),
            "reservoir_change_gwh": storage_change,
            "prior_inflow_estimate_gwh": sum(past_hydro) / 1000 + storage_change
            if past_hydro and storage_change is not None else None,
            "same_week_hydro_gwh": sum(target_hydro) / 1000 if target_hydro else None,
            "no2_to_dk1_gwh": sum(max(flow, 0) for flow in future_exchange) / 1000,
            "dk1_to_no2_gwh": sum(max(-flow, 0) for flow in future_exchange) / 1000,
            "net_no2_to_dk1_gwh": sum(future_exchange) / 1000,
            "import_hours_pct": 100 * mean(flow > 0 for flow in future_exchange),
        }


def association(rows, signal, target):
    valid = [row for row in rows if row[signal] is not None and row[target] is not None]
    dates = [date.fromisoformat(row["exchange_week_start"]) for row in valid]
    observations = np.asarray([(row[signal], row[target]) for row in valid])
    controls = np.column_stack([
        np.ones(len(dates)),
        *[[day.month == month for day in dates] for month in range(2, 13)],
        *[[day.year == year for day in dates] for year in sorted({day.year for day in dates})[1:]],
    ])
    coefficients = np.linalg.lstsq(controls, observations, rcond=None)[0]
    residual = observations - controls @ coefficients
    return {
        "weeks": len(valid),
        "pearson": float(np.corrcoef(observations.T)[0, 1]),
        "pearson_adjusted_for_month_and_year": float(np.corrcoef(residual.T)[0, 1]),
    }


def summary(rows):
    by_water = sorted(rows, key=lambda row: row["reservoir_anomaly_pp"])
    size = len(rows) // 4
    groups = {"driest_quarter": by_water[:size], "wettest_quarter": by_water[-size:]}
    return {
        "matched_weeks": len(rows),
        "first_exchange_week": rows[0]["exchange_week_start"],
        "last_exchange_week": rows[-1]["exchange_week_start"],
        "by_reservoir_quartile": {
            label: {"weeks": len(group), **{
                key: mean(row[key] for row in group)
                for key in ("reservoir_anomaly_pp", "net_no2_to_dk1_gwh", "no2_to_dk1_gwh",
                            "dk1_to_no2_gwh", "import_hours_pct")
            }}
            for label, group in groups.items()
        },
        "correlations": {
            signal: {target: association(rows, signal, target) for target in
                     ("net_no2_to_dk1_gwh", "no2_to_dk1_gwh")}
            for signal in ("reservoir_pct", "reservoir_anomaly_pp", "prior_inflow_estimate_gwh",
                           "same_week_hydro_gwh")
            if sum(row[signal] is not None for row in rows) >= 30
        },
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--download-hydro", action="store_true")
    options = parser.parse_args()
    directory = options.directory
    hydro_path = directory / "no2-hydro-elhub-source.json"
    if options.download_hydro:
        download_hydro(hydro_path, date(2021, 1, 1), date(2026, 11, 11))
    else:
        reservoirs = read_json(directory / "no2-reservoirs-source.json")
        exchange = {utc(row["HourUTC"], assume_utc=True): number(row["ExchangeNO_MWh"])
                    for row in read_json(directory / "no2-dk1-exchange-source.json")}
        hydro = {utc(hour): value for hour, value in read_json(hydro_path).items()} if hydro_path.exists() else {}
        rows = list(weekly_rows(reservoirs, exchange, hydro))
        with (directory / "no2-hydro-export-weeks.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        output = json.dumps(summary(rows), indent=2, allow_nan=False)
        (directory / "no2-hydro-export-summary.json").write_text(output + "\n", encoding="utf-8")
        print(output)
