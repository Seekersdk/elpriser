"""Runtime inputs and inference for the DK1 restload and THE gas challenger."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import lightgbm as lgb
import numpy as np
from sqlalchemy import select

from .db import insert_once
from .features import local_lag
from .germany import GERMANY_FEATURES
from .market_calendar import CALENDAR_FEATURES
from .schema import models, signals
from .timebase import COPENHAGEN, DAY, HOUR, utc, utcnow


RESTLOAD_MODEL = "lightgbm-restload-gas"
SEED_ARTIFACT = Path(__file__).with_name("artifacts") / "restload-gas.json.gz"
AREAS = ("DK1", "DE")
COMPONENTS = ("load", "wind", "solar")
OBSERVATIONS = tuple(f"restload_{name}_mw" for name in COMPONENTS)
LOAD_DELAY = {"DK1": 21 * DAY, "DE": 2 * DAY}
GAS_DAY_DELAY = 2 * DAY
GAS_FEATURES = ("the_gas_price_eur_mwh", "the_gas_change_7d_eur_mwh")
PRESSURE = ("de_excess_restload_gw", "de_excess_restload_times_the")
CONTROL_INDEX = tuple(index for index, name in enumerate(GERMANY_FEATURES) if name not in
                      {"load_mw", "de_load_forecast_mw", "de_recent_load_mw", "de_industry_output_index"})
CONTROL_FEATURES = tuple(GERMANY_FEATURES[index] for index in CONTROL_INDEX)
COMPONENT_WEATHER = {"hour", "weekday", "month", "is_weekend", "lead", *CALENDAR_FEATURES}
AREA_COLUMNS = {
    area: tuple(i for i, name in enumerate(CONTROL_FEATURES) if name in COMPONENT_WEATHER or name.startswith(prefixes))
    for area, prefixes in (("DK1", ("dk1_",)), ("DE", ("de_north_", "de_ruhr_")))
}
PRICE_FEATURES = (*CONTROL_FEATURES, "dk1_predicted_residual_load_mw", "de_predicted_residual_load_mw",
                  *GAS_FEATURES, *PRESSURE)


def gas_day_keys(origin, days):
    limit = origin.astimezone(COPENHAGEN).date() - GAS_DAY_DELAY
    i = bisect_right(days, limit) - 1
    if i < 0 or limit - days[i] > 3 * DAY:
        return None, None
    week_ago = days[i] - 7 * DAY
    previous = bisect_right(days, week_ago) - 1
    last_week = days[previous] if previous >= 0 and week_ago - days[previous] <= 3 * DAY else None
    return days[i], last_week


def gas_at(origin, prices, days):
    newest, previous = gas_day_keys(origin, days)
    value = prices[newest] if newest is not None else np.nan
    return value, value - prices[previous] if previous is not None else np.nan


def gas_pressure(restload_mw, threshold_mw, gas_eur_mwh):
    excess_gw = np.maximum(0, restload_mw - threshold_mw) / 1000
    return excess_gw, excess_gw * gas_eur_mwh


def profile_hours(origin, target, delay):
    for weeks in range(1, 9):
        hour = local_lag(target, 7 * weeks)
        if hour + HOUR + delay <= origin:
            yield hour


def load_profile(rows, origin, target, delay):
    hours = profile_hours(origin, target, delay)
    values = [rows[hour] for hour in hours if hour in rows][:4]
    return mean(values) if values else np.nan


def load_inputs(conn, origin):
    rows = conn.execute(select(signals).where(
        signals.c.start >= origin - 57 * DAY, signals.c.start < origin,
        signals.c.name.in_((*OBSERVATIONS, GAS_FEATURES[0])), signals.c.area.in_(AREAS),
        signals.c.retrieved_at <= origin, signals.c.available_at <= origin,
    ).order_by(signals.c.available_at, signals.c.id)).mappings()
    hourly, gas = defaultdict(dict), {}
    for row in rows:
        start = utc(row["start"], assume_utc=True)
        if row["name"] == GAS_FEATURES[0] and row["area"] == "DE" and row["kind"] == "indicator":
            gas[start.astimezone(COPENHAGEN).date()] = row
        elif row["name"] in OBSERVATIONS and row["kind"] == "observation":
            hourly[row["area"], row["name"]][start] = row
    gas = {day: row for day, row in gas.items() if row["value"] is not None}
    return hourly, gas


def component_profiles(hourly, origin, target):
    values, ids = [], set()
    for area in AREAS:
        hours = list(profile_hours(origin, target, LOAD_DELAY[area]))
        for component in OBSERVATIONS:
            observed = hourly.get((area, component), {})
            rows = [observed[hour] for hour in hours if hour in observed and observed[hour]["value"] is not None][:4]
            values.append(mean(row["value"] for row in rows) if rows else np.nan)
            ids.update(row["id"] for row in rows)
    return values, ids


@dataclass(frozen=True)
class RestloadPoint:
    prediction: float
    missing: tuple[str, ...] = ()
    input_ids: tuple[int, ...] = ()
    dk1_mw: float | None = None
    de_mw: float | None = None
    the_eur_mwh: float | None = None


def predict(artifact, booster, origin, anchor, targets, rows, history, threads):
    if tuple(booster.feature_name()) != PRICE_FEATURES:
        raise ValueError("Incompatible restload feature schema")
    hourly, gas_rows = history
    prices = {day: row["value"] for day, row in gas_rows.items()}
    days = sorted(prices)
    gas = gas_at(origin, prices, days)
    gas_ids = {gas_rows[day]["id"] for day in gas_day_keys(origin, days) if day is not None}
    pending, results = [], []
    for index, (target, (features, baseline, _, quality)) in enumerate(zip(targets, rows, strict=True)):
        missing = []
        if not quality["weather_model_applied"]:
            missing.append("restload_weather")
        if not np.isfinite(gas[0]):
            missing.append(GAS_FEATURES[0])
        if baseline is None:
            missing.append("similar_price")
        if target < anchor:
            missing.append("outside_restload_horizon")
        results.append(RestloadPoint(np.nan, tuple(missing)))
        if not missing:
            control = [features[i] for i in CONTROL_INDEX]
            control[CONTROL_FEATURES.index("ttf_front_eur_mwh")] = None
            profiles, ids = component_profiles(hourly, origin, target)
            pending.append((index, control, profiles, ids | gas_ids))
    if not pending:
        return results
    values = np.asarray([control for _, control, _, _ in pending], dtype=float)
    profiles = np.asarray([profiles for _, _, profiles, _ in pending], dtype=float)
    restloads = []
    for area_index, area in enumerate(AREAS):
        columns = AREA_COLUMNS[area]
        components = []
        for i, name in enumerate(COMPONENTS):
            model = lgb.Booster(model_str=artifact["component_boosters"][area][name])
            inputs = np.column_stack((values[:, columns], profiles[:, area_index * len(COMPONENTS) + i]))
            components.append(np.maximum(0, model.predict(inputs, num_threads=threads)))
        restloads.append(components[0] - components[1] - components[2])
    dk1, de = restloads
    extra = np.column_stack((dk1, de, np.tile(gas, (len(pending), 1)),
                            *gas_pressure(de, artifact["german_threshold_mw"], gas[0])))
    residuals = booster.predict(np.column_stack((values, extra)), num_threads=threads)
    for i, (index, _, _, ids) in enumerate(pending):
        missing = tuple(f"{area.lower()}_{name}_history" for j, area in enumerate(AREAS)
                        for k, name in enumerate(COMPONENTS) if not np.isfinite(profiles[i, j * len(COMPONENTS) + k]))
        if not np.isfinite(gas[1]):
            missing += (GAS_FEATURES[1],)
        results[index] = RestloadPoint(float(rows[index][1] + residuals[i]), missing, tuple(sorted(ids)),
                                      float(dk1[i]), float(de[i]), float(gas[0]))
    return results


def register_model(engine, cfg):
    from .training import write_artifact

    with gzip.open(SEED_ARTIFACT, "rb") as source:
        content = source.read()
    artifact = json.loads(content)
    if artifact["schema"] != 1 or tuple(artifact["feature_names"]) != PRICE_FEATURES:
        raise ValueError("Incompatible bundled restload model")
    version = f"{RESTLOAD_MODEL}-{hashlib.sha256(content).hexdigest()[:16]}"
    with engine.begin() as conn:
        existing = conn.execute(select(models.c.artifact).where(models.c.version == version)).scalar_one_or_none()
        if existing and (cfg.artifact_dir / existing).is_file():
            return {"state": "ok", "version": version, "installed": False}
        filename = write_artifact(cfg, version, artifact)
        insert_once(conn, models, [{"version": version, "model_id": RESTLOAD_MODEL, "created_at": utcnow(),
                                   "artifact": filename, "parameters": artifact["training"],
                                   "evaluation": {"state": "ok", "promotion": "shadow_only"}}])
    return {"state": "ok", "version": version, "installed": True}
