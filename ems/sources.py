from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
import json
import logging
import math
import re
from time import sleep

from defusedxml import ElementTree
import httpx
from sqlalchemy import func, select

from .db import digest, insert_once
from .schema import prices, signals
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc, utcnow
from .weather_time import INTERVAL_SUFFIX, PRECEDING_HOUR, delivery_start

log = logging.getLogger(__name__)
TRANSITION = local_midnight(utc("2025-10-01T00:00Z").date())
WEATHER_FIELDS = {
    "temperature_2m": "degC", "wind_speed_100m": "m/s", "wind_direction_100m": "degree",
    "precipitation": "mm", "shortwave_radiation": "W/m2",
}
WEATHER_AREAS = ("DK1", "DE_NORTH", "DE_RUHR")
ARCHIVE_RELEASE_LAG = 8 * HOUR
FORECAST_TYPES = {
    "Offshore Wind": "offshore_wind_mw", "Onshore Wind": "onshore_wind_mw",
    "Solar Power": "solar_mw", "Solar": "solar_mw", "Consumption": "load_mw",
}
SETTLEMENT_FIELDS = {
    "CentralPowerMWh": "central_mwh", "LocalPowerMWh": "local_mwh",
    "CommercialPowerMWh": "commercial_mwh", "HydroPowerMWh": "hydro_mwh",
    "OffshoreWindLt100MW_MWh": "offshore_small_mwh", "OffshoreWindGe100MW_MWh": "offshore_large_mwh",
    "OnshoreWindLt50kW_MWh": "onshore_small_mwh", "OnshoreWindGe50kW_MWh": "onshore_large_mwh",
    "SolarPowerLt10kW_MWh": "solar_small_mwh", "SolarPowerGe10Lt40kW_MWh": "solar_medium_mwh",
    "SolarPowerGe40kW_MWh": "solar_large_mwh", "SolarPowerSelfConMWh": "solar_self_mwh",
    "ExchangeNO_MWh": "exchange_no_mwh", "ExchangeSE_MWh": "exchange_se_mwh",
    "ExchangeGE_MWh": "exchange_de_mwh", "ExchangeNL_MWh": "exchange_nl_mwh",
    "ExchangeGB_MWh": "exchange_gb_mwh", "ExchangeGreatBelt_MWh": "exchange_gbælt_mwh",
    "GrossConsumptionMWh": "gross_load_mwh",
}
ENTSOE_ZONES = {
    "DK1": "10YDK-1--------W", "DK2": "10YDK-2--------M", "DE": "10Y1001A1001A82H",
    "NO2": "10YNO-2--------T", "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J",
}
NVE_URL = "https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData"
EUROSTAT_INDUSTRY_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sts_inpr_m"
SMARD_URL = "https://www.smard.de/app/chart_data"


class SourceError(RuntimeError):
    """An external source could not provide a readable response."""


class HTTP:
    def __init__(self):
        self.client = httpx.Client(timeout=httpx.Timeout(75, connect=12), follow_redirects=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    def get(self, url, *, params=None, headers=None):
        site = httpx.URL(url).host
        for attempt in range(4):
            try:
                response = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError as error:
                if attempt == 3:
                    raise SourceError(f"{site}: {type(error).__name__}") from None
                sleep(2 ** attempt)
                continue
            if response.is_success or response.status_code == 304:
                return response
            status = response.status_code
            if status == 429:
                delay = retry_after(response)
                if delay > 65 or attempt == 3:
                    raise SourceError(f"{site}: HTTP 429; retry after {delay:.0f} s")
            elif 500 <= status < 600 and attempt < 3:
                delay = 2 ** attempt
            else:
                raise SourceError(f"{site}: HTTP {status}")
            sleep(delay)
        raise AssertionError("Unreachable HTTP retry state")


def retry_after(response):
    header = response.headers.get("retry-after", "")
    try:
        delay = float(header)
    except ValueError:
        try:
            delay = (utc(parsedate_to_datetime(header)) - utcnow()).total_seconds()
        except (TypeError, ValueError):
            match = re.search(r"([0-9]+)\s*seconds", response.text[:500], re.IGNORECASE)
            delay = float(match[1]) if match else 60.0
    return max(1, delay)


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def eds_records(http, cfg, dataset, timestamp, start, end, areas, *, unlimited=False):
    # EDS query boundaries are Danish local time. UTC filtering below is authoritative.
    first = (start.astimezone(COPENHAGEN).date() - DAY).isoformat()
    last = (end.astimezone(COPENHAGEN).date() + DAY).isoformat()
    params = {
        "start": first, "end": last, "filter": json.dumps({"PriceArea": areas}),
        "sort": f"{timestamp},PriceArea" + (",ForecastType" if dataset == "Forecasts_Hour" else ""),
        "limit": 0 if unlimited else cfg.eds_page_size,
    }
    offset = 0
    while True:
        payload = http.get(f"{cfg.eds_url.rstrip('/')}/{dataset}", params={**params, "offset": offset}).json()
        records = payload.get("records")
        if not isinstance(records, list):
            raise SourceError(f"{dataset}: missing records")
        for row in records:
            if start <= utc(row[timestamp], assume_utc=True) < end:
                yield row
        if unlimited or len(records) < cfg.eds_page_size:
            break
        offset += len(records)
        sleep(cfg.eds_pace_seconds)


def price_record(dataset, row, fetched, *, historical=False):
    legacy = dataset == "Elspotprices"
    start = utc(row["HourUTC" if legacy else "TimeUTC"], assume_utc=True)
    minutes = 60 if legacy else 15
    end = start + timedelta(minutes=minutes)
    eur = number(row["SpotPriceEUR" if legacy else "DayAheadPriceEUR"])
    dkk = number(row["SpotPriceDKK" if legacy else "DayAheadPriceDKK"])
    published = row.get("PublishedAtUTC")
    publication = utc(published, assume_utc=True) if published else None
    reconstructed = historical and not publication and end + 2 * DAY < fetched
    available = max(publication, fetched) if publication else (
        end + 2 * DAY if reconstructed else fetched
    )
    record = dict(
        source=f"eds:{dataset}", area=row["PriceArea"], start=start, end=end,
        resolution_minutes=minutes, eur_mwh=eur, dkk_mwh=dkk, published_at=publication,
        retrieved_at=fetched, available_at=available,
        availability_basis="settled_proxy" if reconstructed else "first_seen",
        quality="ok" if eur is not None else "missing", source_version=None,
    )
    record["digest"] = digest([record[key] for key in ("source", "area", "start", "end",
                                                     "eur_mwh", "dkk_mwh", "published_at")])
    return record


def store_prices(conn, records):
    if not records:
        return 0
    source = records[0]["source"]
    areas = {row["area"] for row in records}
    start, end = min(row["start"] for row in records), max(row["start"] for row in records)
    latest = select(func.max(prices.c.id)).where(
        prices.c.source == source, prices.c.area.in_(areas), prices.c.start.between(start, end)
    ).group_by(prices.c.area, prices.c.start)
    existing = {
        (row.area, utc(row.start, assume_utc=True)): row.digest
        for row in conn.execute(select(prices.c.area, prices.c.start, prices.c.digest).where(prices.c.id.in_(latest)))
    }
    new = []
    for row in records:
        key = row["area"], row["start"]
        if existing.get(key) == row["digest"]:
            continue
        if key in existing and row["availability_basis"] == "settled_proxy":
            row = {**row, "availability_basis": "first_seen", "available_at": row["retrieved_at"]}
        new.append(row)
        existing[key] = row["digest"]
    for offset in range(0, len(new), 2000):
        conn.execute(prices.insert(), new[offset:offset + 2000])
    return len(new)


def import_prices(engine, http, cfg, start, end, *, backfill=False):
    results = {}
    for dataset, timestamp, a, b in (
        ("DayAheadPrices", "TimeUTC", max(start, TRANSITION), end),
        ("Elspotprices", "HourUTC", start, min(end, TRANSITION)),
    ):
        if a >= b:
            continue
        # Consume the single dataset request before stamping its first-seen time.
        records = list(eds_records(http, cfg, dataset, timestamp, a, b, cfg.area_list, unlimited=True))
        fetched = utcnow()
        parsed = [price_record(dataset, row, fetched, historical=backfill) for row in records]
        with engine.begin() as conn:
            inserted = store_prices(conn, parsed)
        coverage = defaultdict(int)
        for row in parsed:
            if row["eur_mwh"] is not None:
                coverage[row["area"]] += 1
        results[dataset] = {"read": len(records), "inserted": inserted, "areas": dict(coverage)}
    return results


def signal(source, name, area, kind, unit, start, end, value, fetched, *,
           issued=None, published=None, available=None, basis="first_seen", version=None):
    value = number(value)
    row = dict(source=source, name=name, area=area, kind=kind, unit=unit, start=start, end=end,
               value=value, retrieved_at=fetched, issued_at=issued, published_at=published,
               available_at=available or fetched, availability_basis=basis,
               source_version=version, quality="missing" if value is None else "ok")
    # Live weather vintages are snapshots even when unchanged.
    row["digest"] = digest([source, name, area, kind, unit, start, end, value, issued, published, version])
    return row


def persist_signals(engine, rows):
    with engine.begin() as conn:
        insert_once(conn, signals, rows)
    return {"rows_read": len(rows), "missing": sum(r["value"] is None for r in rows)}


def weather_locations(cfg):
    return {
        "DK1": (cfg.weather_latitude, cfg.weather_longitude),
        "DE_NORTH": (cfg.weather_de_north_latitude, cfg.weather_de_north_longitude),
        "DE_RUHR": (cfg.weather_de_ruhr_latitude, cfg.weather_de_ruhr_longitude),
    }


def weather_version_prefix(cfg, coordinates):
    latitude, longitude = coordinates
    return f"{cfg.weather_model}/{latitude:g},{longitude:g}/"


def weather(http, cfg, *, run=None, start=None, end=None):
    observation = start is not None
    locations = weather_locations(cfg)
    if observation:
        locations = {"DK1": locations["DK1"]}
    params = {
        "latitude": ",".join(str(lat) for lat, _ in locations.values()),
        "longitude": ",".join(str(lon) for _, lon in locations.values()), "timezone": "GMT",
        "hourly": ",".join(WEATHER_FIELDS), "wind_speed_unit": "ms",
    }
    if observation:
        # A value timestamped at the exclusive end describes the final hour of solar/rain.
        params.update(start_date=start.date().isoformat(), end_date=end.date().isoformat())
        endpoint = cfg.weather_observation_url
    else:
        params.update(models=cfg.weather_model, forecast_days=10)
        endpoint = cfg.weather_url
        if run:
            params["run"] = run.strftime("%Y-%m-%dT%H:%M")
            endpoint = cfg.weather_archive_url
    if cfg.weather_api_key.get_secret_value():
        params["apikey"] = cfg.weather_api_key.get_secret_value()
    raw = http.get(endpoint, params=params).json()
    fetched = utcnow()
    recorded_version = run.isoformat() if run else (
        "historical_reanalysis" if observation else fetched.isoformat()
    )
    # A run initialization is not its publication. Archived IFS uses an explicit conservative lag.
    available = run + ARCHIVE_RELEASE_LAG if run else fetched
    responses = raw if isinstance(raw, list) else [raw]
    if len(responses) != len(locations):
        raise SourceError("Open-Meteo: unexpected number of weather locations")
    result = []
    for (area, coordinates), response in zip(locations.items(), responses, strict=True):
        data = response["hourly"]
        times = data["time"]
        version = weather_version_prefix(cfg, coordinates) + recorded_version
        for requested, unit in WEATHER_FIELDS.items():
            field_version = version + INTERVAL_SUFFIX if requested in PRECEDING_HOUR else version
            values = data.get(requested, [None] * len(times))
            if len(values) != len(times):
                raise SourceError(f"Open-Meteo: misaligned {area}/{requested}")
            for time, value in zip(times, values, strict=True):
                stamp = utc(time, assume_utc=True)
                valid = stamp - HOUR if requested in PRECEDING_HOUR else stamp
                if observation and not start <= valid < end:
                    continue
                result.append(signal(
                    "open-meteo" if not observation else "open-meteo:reanalysis", requested, area,
                    "observation" if observation else "forecast", unit, valid, valid + HOUR,
                    value, fetched, issued=run, available=available,
                    basis="run_plus_8h" if run else "first_seen", version=field_version,
                ))
    return result


def missing_weather_hours(conn, cfg, run):
    start = run + ARCHIVE_RELEASE_LAG
    end = start + 7 * DAY
    versions = {area: weather_version_prefix(cfg, coords) + run.isoformat()
                for area, coords in weather_locations(cfg).items()}
    missing = {(area, name, hour) for hour in hours_between(start, end)
               for area in versions for name in WEATHER_FIELDS}
    stored = select(signals.c.area, signals.c.name, signals.c.start, signals.c.source_version).where(
        signals.c.source == "open-meteo", signals.c.kind == "forecast",
        signals.c.issued_at == run, signals.c.availability_basis == "run_plus_8h",
        signals.c.start >= start, signals.c.start < end + HOUR, signals.c.value.is_not(None),
        signals.c.name.in_(WEATHER_FIELDS), signals.c.area.in_(versions),
        signals.c.source_version.in_([v + suffix for v in versions.values() for suffix in ("", INTERVAL_SUFFIX)]),
    )
    for area, name, hour, version in conn.execute(stored):
        if version.removesuffix(INTERVAL_SUFFIX) == versions[area]:
            missing.discard((area, name, delivery_start(name, utc(hour, assume_utc=True), version)))
    return missing


def backfill_weather(engine, cfg, start, end, step_days):
    start, end = utc(start), utc(end)
    if start >= end or not 1 <= step_days <= 14:
        raise ValueError("Use start < end and a step between 1 and 14 days")
    if end > utcnow() or start != floor_hour(start) or start.hour not in (0, 6, 12, 18):
        raise ValueError("Use a historical range starting on a UTC run hour (00, 06, 12, 18)")
    imported, skipped, incomplete, errors = 0, 0, 0, []
    run = start
    with HTTP() as http:
        while run < end:
            with engine.connect() as conn:
                missing = missing_weather_hours(conn, cfg, run)
            if not missing:
                skipped += 1
            else:
                try:
                    rows = weather(http, cfg, run=run)
                    usable = [row for row in rows if row["value"] is not None]
                    persist_signals(engine, usable)
                    missing.difference_update((row["area"], row["name"], row["start"]) for row in usable)
                    if missing:
                        incomplete += 1
                        counts = defaultdict(int)
                        for area, name, _ in missing:
                            counts[f"{area}/{name}"] += 1
                        errors.append({"run": run, "message": "Incomplete seven-day weather forecast",
                                       "missing_hours_by_field": dict(sorted(counts.items()))})
                    else:
                        imported += 1
                    sleep(1)
                except SourceError as error:
                    errors.append({"run": run, "message": str(error)})
                    if "HTTP 429" in str(error):
                        break
            run += step_days * DAY
    return {"state": ("partial" if incomplete or imported or skipped else "error") if errors else "ok",
            "runs_imported": imported, "runs_skipped": skipped, "runs_incomplete": incomplete, "errors": errors}


def grid_forecasts(http, cfg, start, end):
    rows = list(eds_records(http, cfg, "Forecasts_Hour", "HourUTC", start, end, ["DK1", "DK2"], unlimited=True))
    fetched = utcnow()
    result = []
    for row in rows:
        name = FORECAST_TYPES.get(row["ForecastType"], "eds_" + re.sub(r"[^a-z0-9]+", "_", row["ForecastType"].lower()))
        valid = utc(row["HourUTC"], assume_utc=True)
        issued = utc(row["TimestampUTC"], assume_utc=True) if row.get("TimestampUTC") else None
        # In this dataset TimestampUTC labels the current snapshot, not every day-ahead revision.
        value = row.get("ForecastCurrent")
        result.append(signal("eds:Forecasts_Hour", name, row["PriceArea"], "forecast", "MW",
                             valid, valid + HOUR, value, fetched, issued=issued,
                             version=issued.isoformat() if issued else None))
    return result


def grid_settlement(http, cfg, start, end):
    rows = list(eds_records(http, cfg, "ProductionConsumptionSettlement", "HourUTC",
                            start, end, ["DK1", "DK2"], unlimited=True))
    fetched = utcnow()
    result = []
    for row in rows:
        valid = utc(row["HourUTC"], assume_utc=True)
        for column, name in SETTLEMENT_FIELDS.items():
            result.append(signal("eds:ProductionConsumptionSettlement", name, row["PriceArea"], "observation",
                                 "MWh", valid, valid + HOUR, row.get(column), fetched))
    return result


def reservoirs(http):
    raw = http.get(NVE_URL).json()
    fetched = utcnow()
    latest_date = fetched.astimezone(COPENHAGEN).date() - 35 * DAY
    result = []
    for row in raw:
        if row["omrType"] != "EL" or row["dato_Id"] < latest_date.isoformat():
            continue
        start = utc(row["dato_Id"] + "T00:00Z")
        result.append(signal("nve", "reservoir_fill", f"NO{row['omrnr']}", "indicator", "fraction",
                             start, start + 7 * DAY, row["fyllingsgrad"], fetched))
    return result


def gas_storage(http, cfg):
    url = "https://agsi.gie.eu/api"
    payload = http.get(url, params={"type": "eu", "size": "14"},
                       headers={"x-key": cfg.gie_api_key.get_secret_value()}).json()
    fetched = utcnow()
    result = []
    for row in payload["data"]:
        start = utc(row["gasDayStart"] + "T00:00Z")
        result.append(signal("gie:agsi", "gas_storage_fill", "EU", "indicator", "percent",
                             start, start + DAY, row["full"], fetched))
    return result


def german_industry(http):
    raw = http.get(EUROSTAT_INDUSTRY_URL, params={
        "freq": "M", "geo": "DE", "nace_r2": "B-D", "s_adj": "SCA", "unit": "I21", "lastTimePeriod": 12,
    }).json()
    if raw.get("id", [])[-1:] != ["time"] or any(length != 1 for length in raw["size"][:-1]):
        raise SourceError("Eurostat: expected one German industrial production series")
    index = raw["dimension"]["time"]["category"]["index"]
    values = raw.get("value", {})
    fetched = utcnow()
    result = []
    for month, position in sorted(index.items()):
        start = utc(month + "-01T00:00Z")
        end = (start + 32 * DAY).replace(day=1)
        value = values.get(str(position)) if isinstance(values, dict) else values[position]
        # The API contains revised observations. The dataset update timestamp is not a release vintage per month.
        result.append(signal("eurostat:sts_inpr_m", "de_industry_output_index", "DE", "indicator",
                             "index_2021_100", start, end, value, fetched, version=raw.get("updated")))
    return result


def german_grid_load(http, start, end, *, forecast):
    series = 411 if forecast else 410
    root = f"{SMARD_URL}/{series}/DE"
    index = http.get(f"{root}/index_quarterhour.json").json()["timestamps"]
    start_ms, end_ms = ((start - 8 * DAY).timestamp() * 1000, end.timestamp() * 1000)
    result = []
    step = timedelta(minutes=15)
    for window in sorted(window for window in index if start_ms <= window < end_ms):
        payload = http.get(f"{root}/{series}_DE_quarterhour_{window}.json").json()
        fetched = utcnow()
        created = payload.get("meta_data", {}).get("created", window)
        for time, value in payload["series"]:
            valid = datetime.fromtimestamp(time / 1000, UTC)
            if not start <= valid < end or (not forecast and valid + step > fetched):
                continue
            # SMARD supplies energy per interval. MW is the corresponding average power.
            mwh = number(value)
            result.append(signal(
                f"smard:{series}", "load_mw", "DE", "forecast" if forecast else "observation", "MW",
                valid, valid + step, None if mwh is None else 4 * mwh, fetched, version=f"{window}/{created}",
            ))
    return result


def licensed_indicators(path):
    fetched = utcnow()
    result = []
    expected = {"ttf_front_eur_mwh": "EUR/MWh", "eua_eur_t": "EUR/t"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            start, end, published = (utc(row[col]) for col in ("start", "end", "published_at"))
            if end <= start or published > fetched or row["name"] not in expected:
                raise SourceError("Invalid licensed indicator interval, indicator name or publication time")
            result.append(signal("licensed:" + row["source"][:48], row["name"], "EU", "indicator",
                                 expected[row["name"]], start, end, row["value"], fetched,
                                 published=published, available=published, basis="provider_attested",
                                 version=row["version"]))
    return result


def entsoe_document(content):
    root = ElementTree.fromstring(content)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    if root.tag == "Acknowledgement_MarketDocument":
        codes = {e.text for e in root.findall(".//Reason/code")}
        reasons = " ".join(e.text or "" for e in root.findall(".//Reason/text")).lower()
        if "no matching data" in reasons or "no data found" in reasons:
            return None
        raise SourceError(f"ENTSO-E acknowledgement codes: {sorted(codes)}")
    return root


def entsoe_load(http, cfg, start, end, *, area="DK1"):
    result = []
    domain = ENTSOE_ZONES[area]
    for process, kind in (("A01", "forecast"), ("A16", "observation")):
        params = {
            "securityToken": cfg.entsoe_token.get_secret_value(), "documentType": "A65",
            "processType": process, "outBiddingZone_Domain": domain,
            "periodStart": start.strftime("%Y%m%d%H%M"), "periodEnd": end.strftime("%Y%m%d%H%M"),
        }
        response = http.get("https://web-api.tp.entsoe.eu/api", params=params)
        root = entsoe_document(response.content)
        if root is None:
            continue
        fetched = utcnow()
        created = root.findtext("createdDateTime")
        issued = utc(created) if created else None
        version = f"{root.findtext('mRID', '')}/{root.findtext('revisionNumber', '')}"[:128]
        for series in root.findall("TimeSeries"):
            for period in series.findall("Period"):
                period_start = utc(period.findtext("timeInterval/start"))
                period_end = utc(period.findtext("timeInterval/end"))
                match = re.fullmatch(r"PT([0-9]+)([MH])", period.findtext("resolution") or "")
                if not match:
                    raise SourceError("ENTSO-E resolution not supported")
                step = timedelta(minutes=int(match[1]) * (60 if match[2] == "H" else 1))
                observed = {int(p.findtext("position")): p.findtext("quantity") for p in period.findall("Point")}
                value = None
                for index in range(1, (period_end - period_start) // step + 1):
                    value = observed.get(index, value if series.findtext("curveType") == "A03" else None)
                    valid = period_start + step * (index - 1)
                    result.append(signal("entsoe:A65", "load_mw", area, kind, "MW", valid,
                                         valid + step, value, fetched, issued=issued, version=version))
    return result
