"""Version actual production and gas inputs for the restload challenger."""

from collections import defaultdict
from datetime import date
import json

import numpy as np

from .restload import GAS_DAY_DELAY, GAS_FEATURES, LOAD_DELAY, OBSERVATIONS
from .sources import number, signal
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, local_midnight, utc, utcnow


EDS_COLUMNS = (
    "GrossConsumptionMWh", "OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh",
    "OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh",
    "SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh",
)
GERMAN_POWER = "https://api.energy-charts.info/v2/public_power"


def dk1_hourly(payload):
    result = {}
    for row in payload["records"]:
        parts = [number(row[column]) for column in EDS_COLUMNS]
        if all(value is not None for value in parts):
            # MWh over one complete hour is numerically equal to MW averaged over that hour.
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
        load, land, sea, solar = map(number, (values["load"], values["wind_onshore"], values["wind_offshore"], values["solar"]))
        if all(value is not None for value in (load, land, sea, solar)):
            by_hour[floor_hour(valid)][valid] = (load, land + sea, solar)
    return {hour.isoformat(): np.mean(tuple(intervals.values()), axis=0).tolist()
            for hour, intervals in by_hour.items() if len(intervals) == 60 // step}


def gas_series(records):
    prices = {}
    for row in records:
        value = number(row.get("THEPriceDKK_kWh"))
        rate = number(row.get("ExchangeRateEUR_DKK"))
        if value is not None and rate is not None and rate > 0:
            # The source quotes DKK per 100 EUR and gas prices per kWh.
            gas_day = date.fromisoformat(row["GasDay"][:10])
            prices[gas_day] = value * 100_000 / rate
    return prices


def component_signals(area, source, series, fetched):
    result = []
    for key, values in series.items():
        start = utc(key)
        end = start + HOUR
        if end <= fetched:
            for name, value in zip(OBSERVATIONS, values, strict=True):
                result.append(signal(source, name, area, "observation", "MW", start, end, value, fetched,
                                     available=max(fetched, end + LOAD_DELAY[area]), basis="first_seen_with_label_delay"))
    return result


def dk1_components(http, cfg, lookback=60):
    today = utcnow().astimezone(COPENHAGEN).date()
    data = http.get(f"{cfg.eds_url.rstrip('/')}/ProductionConsumptionSettlement", params={
        "start": (today - lookback * DAY).isoformat(), "end": today.isoformat(), "limit": 0,
        "filter": json.dumps({"PriceArea": ["DK1"]}), "columns": ",".join(("HourUTC", *EDS_COLUMNS)),
    }).json()
    return component_signals("DK1", "eds:ProductionConsumptionSettlement", dk1_hourly(data), utcnow())


def german_components(http, lookback=60):
    today = utcnow().astimezone(COPENHAGEN).date()
    data = http.get(GERMAN_POWER, params={"country": "de", "start": (today - lookback * DAY).isoformat(),
                                         "end": today.isoformat()}).json()
    return component_signals("DE", "energy-charts:public_power", german_hourly(data), utcnow())


def gas_signals(http, cfg):
    today = utcnow().astimezone(COPENHAGEN).date()
    source = "GasDailyBalancingPrice"
    data = http.get(f"{cfg.eds_url.rstrip('/')}/{source}", params={
        "start": (today - 24 * DAY).isoformat(), "end": (today + DAY).isoformat(), "limit": 0,
        "columns": "GasDay,THEPriceDKK_kWh,ExchangeRateEUR_DKK",
    }).json()
    fetched = utcnow()
    return [signal(f"eds:{source}", GAS_FEATURES[0], "DE", "indicator", "EUR/MWh", local_midnight(day),
                   local_midnight(day + DAY), value, fetched, available=max(fetched, local_midnight(day + GAS_DAY_DELAY)),
                   basis="first_seen_d_plus_2") for day, value in gas_series(data["records"]).items() if day <= today]
