from collections import defaultdict
from functools import lru_cache
import logging
from statistics import mean
from uuid import uuid4

import numpy as np
from lightgbm.basic import LightGBMError
from sqlalchemy import func, select

from .baselines import RECENT_BASELINE, recent_days, recent_prediction
from .battery import plan_rows
from .coupling import COUPLED_MODEL, coupled_prediction, de_predict, german_sample
from .db import insert_once, jsonable
from .features import FEATURE_NAMES, QUARTER, PriceBook, SignalBook, feature_row
from .germany import (
    COOLING_BASE_C, GERMANY_FEATURES, GERMANY_MODEL, HEATING_BASE_C, THERMAL_FEATURES,
    germany_prediction, germany_row,
)
from .intelligence import load_news, news_as_of, score_news
from .market_calendar import CALENDAR_VERSION
from .restload import RESTLOAD_MODEL, load_inputs as load_restload_inputs, predict as restload_predict
from .schema import battery_plans, models, points, promotions, runs
from .sources import WEATHER_AREAS
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_hours, utcnow
from .training import file_content, get_booster, interval, lead_bin, model_prediction
from .weather_time import SOURCE_HOUR

BASELINE = "baseline-v1"
log = logging.getLogger(__name__)


def price_level(value, thresholds):
    if value is None or thresholds is None:
        return None
    low, high, very_high = thresholds
    if low == very_high:
        return "normal"
    return "cheap" if value <= low else "very_expensive" if value > very_high else "expensive" if value > high else "normal"


def thresholds(values):
    return np.quantile(values, [.25, .75, .90]).tolist() if len(values) >= 24 else None


def seasonal_thresholds(book, start, cutoff, target_times):
    historical = defaultdict(list)
    groups = {target.astimezone(COPENHAGEN).month for target in target_times}
    for ts in hours_between(start - 3 * 365 * DAY, start):
        month = ts.astimezone(COPENHAGEN).month
        if month in groups:
            price = book.hour("DK1", ts, cutoff)
            if price:
                historical[month].append(price.eur)
    return {month: thresholds(values) for month, values in historical.items()}


def forecast_summary(points_, artifact, start):
    seven_days = [p for p in points_ if p["start"] < start + 7 * DAY]
    grouped = defaultdict(list)
    for point in seven_days:
        grouped[point["start"].astimezone(COPENHAGEN).date()].append(point)
    daily = []
    complete = {}
    for day, values in grouped.items():
        prices = [value["eur_mwh"] for value in values if value["eur_mwh"] is not None]
        full = len(prices) == local_hours(day)
        daily.append({
            "day": day, "complete": full, "hours": len(prices), "expected_hours": local_hours(day),
            "official_hours": sum(v["status"] == "official" for v in values),
            "average_eur_mwh": mean(prices) if prices else None, "min_eur_mwh": min(prices, default=None),
            "max_eur_mwh": max(prices, default=None),
        })
        if full:
            complete[day] = (daily[-1], values)
    windows = []
    for one, two in zip(seven_days, seven_days[1:]):
        if one["eur_mwh"] is not None and two["eur_mwh"] is not None:
            windows.append({"start": one["start"], "end": two["end"],
                            "average_eur_mwh": mean((one["eur_mwh"], two["eur_mwh"])),
                            "official": one["status"] == two["status"] == "official"})
    cheapest = sorted(windows, key=lambda w: w["average_eur_mwh"])
    most_expensive = sorted(windows, key=lambda w: -w["average_eur_mwh"])

    def nonoverlap(window_list):
        selected = []
        for window in window_list:
            if not any(s["start"] < window["end"] and window["start"] < s["end"] for s in selected):
                selected.append(window)
            if len(selected) == 3:
                break
        return selected

    pairwise = []
    dates = list(complete)
    blocks = artifact.get("calibration", {}).get("blocks", [])
    for i, a in enumerate(dates):
        for b in dates[i + 1:]:
            scores = []
            a_points, b_points = complete[a][1], complete[b][1]
            if all(p["status"] == "official" for p in a_points + b_points):
                x = complete[a][0]["average_eur_mwh"]
                y = complete[b][0]["average_eur_mwh"]
                pairwise.append({"a": a, "b": b, "p_a_cheaper": float(x < y), "p_tie": float(x == y),
                                 "n": None, "method": "official_prices"})
                continue
            if any(p["p10"] is None for p in a_points + b_points if p["status"] == "predicted"):
                continue
            for block in blocks:
                means = []
                for day_points in (a_points, b_points):
                    path = []
                    for p in day_points:
                        residual = 0 if p["status"] == "official" else block.get(p["_lead_key"])
                        if residual is None:
                            break
                        path.append(p["eur_mwh"] + residual)
                    if len(path) != len(day_points):
                        break
                    means.append(mean(path))
                if len(means) == 2:
                    scores.append(int(means[0] < means[1]))
            if len(scores) >= 14:
                pairwise.append({"a": a, "b": b, "p_a_cheaper": mean(scores), "n": len(scores),
                                 "method": "held_out_residual_paths"})
    rank = sorted((v[0] for v in complete.values()), key=lambda v: v["average_eur_mwh"])
    return jsonable({
        "daily": daily, "cheapest_day": rank[0] if rank else None, "most_expensive_day": rank[-1] if rank else None,
        "charge_windows": nonoverlap(cheapest), "sale_windows": nonoverlap(most_expensive),
        "day_comparisons": pairwise, "weekly_thresholds_eur_mwh": thresholds(
            [p["eur_mwh"] for p in seven_days if p["eur_mwh"] is not None]
        ),
    })


def select_models(conn, include_news, origin):
    latest = select(func.max(models.c.created_at).label("at"), models.c.model_id).where(
        models.c.created_at <= origin
    ).group_by(models.c.model_id).subquery()
    picked = conn.execute(select(models).join(
        latest, (latest.c.model_id == models.c.model_id) & (latest.c.at == models.c.created_at)
    ).order_by(models.c.created_at, models.c.version)).mappings().all()
    result = {r["version"]: r for r in picked if include_news or r["model_id"] != "lightgbm-news"}
    champion_query = select(models).join(promotions, promotions.c.version == models.c.version).where(
        promotions.c.area == "DK1", promotions.c.selected_at <= origin
    )
    if not include_news:
        champion_query = champion_query.where(models.c.model_id != "lightgbm-news")
    champion_model = conn.execute(champion_query.order_by(promotions.c.selected_at.desc(), promotions.c.id.desc())
                                  .limit(1)).mappings().first()
    if champion_model:
        result[champion_model["version"]] = champion_model
    else:
        champion_model = max((r for r in result.values() if r["model_id"] == "baseline"),
                             key=lambda r: r["created_at"], default=None)
    return list(result.values()), champion_model["version"] if champion_model else BASELINE


def germany_forecast_rows(book, signals_book, origin, targets, weather_enabled):
    rows = []
    for target in targets:
        legacy, baseline, observed, diagnostics = feature_row(
            book, signals_book, origin, target, track=True, focus_germany=True,
        )
        values, supported, extra = germany_row(book, signals_book, origin, target, legacy, track=True)
        use_weather = weather_enabled and supported
        provenance = {
            "prices": sorted(set(observed["prices"]) | set(extra["prices"])) if use_weather else observed["baseline_prices"],
            "signals": sorted(set(observed["signals"]) | set(extra["signals"])) if use_weather else [],
        }
        quality = {
            "missing_features": [name for name, value in zip(GERMANY_FEATURES, values, strict=True) if value is None],
            "availability_assumptions": sorted(set(diagnostics["availability_assumptions"]) | set(extra["availability"]))
                                        if use_weather else [],
            "weather_model_applied": use_weather,
        }
        rows.append((values, baseline, provenance, quality))
    return rows


def generate(engine, cfg, *, origin=None):
    origin = origin or utcnow()
    start = floor_hour(origin)
    cycle = str(uuid4())
    with engine.begin() as conn:
        insert_once(conn, models, [dict(version=BASELINE, model_id="baseline", created_at=origin, artifact=None,
                                        parameters={"method": "four_week_same_local_hour_median"},
                                        evaluation={})])
        active, selected = select_models(conn, bool(cfg.openai_api_key.get_secret_value()), origin)
        if not cfg.restload_enabled:
            active = [row for row in active if row["model_id"] != RESTLOAD_MODEL]
        if selected == BASELINE and not any(r["version"] == BASELINE for r in active):
            active.append(conn.execute(select(models).where(models.c.version == BASELINE)).mappings().one())
        book = PriceBook.load(conn, start - 3 * 365 * DAY, start + 3 * DAY, origin,
                              cfg.area_list, neighbor_start=start - 35 * DAY)
        sb = SignalBook.load(conn, start - 30 * DAY, start + 10 * DAY, origin)
        restload_inputs = load_restload_inputs(conn, origin) if any(row["model_id"] == RESTLOAD_MODEL for row in active) else None
        news = load_news(conn, origin - 7 * DAY, origin) if cfg.openai_api_key.get_secret_value() else []

    official = {time: price for time in hours_between(start, start + 3 * DAY)
                if (price := book.hour("DK1", time, origin))}
    native = {}
    for hour in hours_between(start, start + 3 * DAY):
        native[hour] = [r for i in range(4) if (r := book.native("DK1", hour + i * QUARTER, origin))
                        and r["eur_mwh"] is not None]
    official_until = max((r["end"] for group in native.values() for r in group), default=None)
    anchor = floor_hour(official_until + HOUR - QUARTER) if official_until else start
    end = anchor + 168 * HOUR
    targets = list(hours_between(start, end))
    @lru_cache(maxsize=4)
    def rows_for(alignment, german):
        view = sb.with_weather_alignment(alignment)
        if german:
            return germany_forecast_rows(book, view, origin, targets, cfg.weather_enabled)
        return [feature_row(book, view, origin, target, track=True) for target in targets]

    recent_profile = recent_days(book, origin) if any(r["model_id"] == RECENT_BASELINE for r in active) else []
    seasonal = seasonal_thresholds(book, start, origin, targets)
    active_news = news_as_of(news, origin)
    news_data = [score_news(active_news, target) for target in targets]
    requests, unavailable = [], []
    for version in active:
        kind = version["model_id"]
        uses_weather = kind in (GERMANY_MODEL, COUPLED_MODEL, RESTLOAD_MODEL)
        alignment = version["parameters"].get("weather_alignment", SOURCE_HOUR)
        model_rows = rows_for(alignment, uses_weather)
        baseline_values = [row[1] for row in model_rows]
        de_quotes = [None] * len(targets)
        restload_points = [None] * len(targets)
        uses_price_baseline = kind in ("baseline", RECENT_BASELINE)
        if kind == RECENT_BASELINE:
            recent = [recent_prediction(recent_profile, value, origin, target, track=True)
                      for value, target in zip(baseline_values, targets, strict=True)]
            estimates, reference_days = zip(*recent, strict=True)
        else:
            estimates, reference_days = baseline_values, [()] * len(targets)
        try:
            artifact = file_content(cfg, version)
            booster = get_booster(artifact)
            if kind == GERMANY_MODEL:
                model_features = booster.feature_name() if booster else GERMANY_FEATURES
                predictions = germany_prediction(
                    booster, [row[0] for row in model_rows], estimates,
                    [row[3]["weather_model_applied"] for row in model_rows], cfg.model_threads,
                )
            elif kind == COUPLED_MODEL:
                model_features = booster.feature_name()
                stage1 = get_booster({"booster": artifact["de_stage_booster"]})
                previous = get_booster({"booster": artifact["weather_booster"]})
                de_samples = [german_sample(book, origin, target, row[0], track=True)
                              for target, row in zip(targets, model_rows, strict=True)]
                de_quotes = de_predict(stage1, de_samples, cfg.model_threads)
                values = [row[0] for row in model_rows]
                supported = [row[3]["weather_model_applied"] for row in model_rows]
                fallback = germany_prediction(previous, values, estimates, supported, cfg.model_threads)
                predictions = coupled_prediction(booster, values, estimates, supported, de_quotes, fallback,
                                                  cfg.model_threads)
            elif kind == RESTLOAD_MODEL:
                model_features = booster.feature_name()
                restload_points = restload_predict(artifact, booster, origin, anchor, targets, model_rows,
                                                   restload_inputs, cfg.model_threads)
                predictions = [point.prediction for point in restload_points]
            else:
                predictions = model_prediction(booster, kind, [v[0] for v in model_rows], estimates,
                                               cfg.model_threads, [n[0] for n in news_data])
        except (ValueError, OSError, KeyError, AttributeError, LightGBMError) as error:
            unavailable.append(version["version"])
            log.error("Model %s unavailable: %s", version["version"], type(error).__name__)
            if not uses_price_baseline:
                continue
            artifact = {}
            predictions = model_prediction(None, kind, [], estimates, cfg.model_threads)
        forecast_id = str(uuid4())
        pending = []
        for target, prediction, (_, baseline, provenance, diagnostics), (_, event_ids), days, de_quote, restload in zip(
            targets, predictions, model_rows, news_data, reference_days, de_quotes, restload_points, strict=True
        ):
            lead = int((target - start) / HOUR)
            after = int((target - anchor) / HOUR)
            known = official.get(target)
            dkk, bounds = None, [None, None, None]
            input_ids = {k: v for k, v in provenance.items() if k != "baseline_prices"}
            quality = {**diagnostics}
            if uses_weather:
                quality["missing_features"] = [name for name in quality["missing_features"] if name in model_features]
            if restload is not None:
                quality["missing_features"].extend(restload.missing)
                quality.update(restload_model_applied=bool(np.isfinite(prediction)), dk1_restload_mw=restload.dk1_mw,
                               de_restload_mw=restload.de_mw, the_gas_eur_mwh=restload.the_eur_mwh)
                if restload.input_ids:
                    input_ids["restload_signals"] = list(restload.input_ids)
                    input_ids["signals"] = sorted(set(input_ids["signals"]) | set(restload.input_ids))
            if uses_price_baseline:
                input_ids = {"prices": provenance["baseline_prices"], "signals": []}
                quality = {"missing_features": [] if baseline is not None else ["similar_price"],
                           "availability_assumptions": []}
            if known:
                status, eur, dkk = "official", known.eur, known.dkk / 1000 if known.dkk is not None else None
                input_ids = {"prices": list(known.ids), "signals": []}
                quality = {"missing_features": [], "availability_assumptions": [],
                           "official_native_count": len(known.ids)}
            elif np.isfinite(prediction) and baseline is not None:
                status, eur = "predicted", float(prediction)
                calibration = artifact.get("calibration", {})
                bucket = calibration.get("bins", {}).get(str(lead_bin(lead)), {})
                bounds = interval(eur, lead, calibration, released_only=True)
                quality["interval"] = (
                    "empirical_residual" if bounds[0] is not None else
                    "failed_holdout_coverage" if bucket.get("holdout_coverage") is not None else "unavailable"
                )
                quality["interval_holdout_coverage"] = bucket.get("holdout_coverage")
                quality["interval_holdout_n"] = bucket.get("holdout_n", 0)
                if uses_weather and not quality["weather_model_applied"]:
                    bounds = [None, None, None]
                    quality["interval"] = "baseline_fallback"
                if de_quote is not None:
                    used = quality["weather_model_applied"] and de_quote.value is not None
                    quality.update(de_lu_price_eur_mwh=de_quote.value, de_lu_price_status=de_quote.status,
                                   de_lu_price_used=used)
                    if used:
                        input_ids["de_lu_price_inputs"] = list(de_quote.price_ids)
                        input_ids["prices"] = sorted(set(input_ids["prices"]) | set(de_quote.price_ids))
                    else:
                        if de_quote.value is None:
                            quality["missing_features"].append("de_lu_price_at_issue")
                        bounds = [None, None, None]
                        if quality["weather_model_applied"]:
                            quality["interval"] = "weather_fallback"
                if kind == "lightgbm-news":
                    input_ids = {**input_ids, "market_events": event_ids}
                if kind == RECENT_BASELINE:
                    quality["recent_price_profile_applied"] = bool(days)
                    if days:
                        input_ids["recent_price_days"] = list(days)
            else:
                eur, status = None, "missing"
            if not known and native.get(target):
                input_ids["partial_official_prices"] = [r["id"] for r in native[target]]
                quality["official_native_count"] = len(native[target])
            if not known and after < 0:
                quality["official_feed_gap"] = True
            if eur is not None and dkk is None:
                dkk = eur * cfg.eur_dkk / 1000
                quality = {**quality, "currency_basis": "configured_eur_dkk"}
            elif eur is not None:
                quality = {**quality, "currency_basis": "provider_dkk"}
            pending.append(dict(
                forecast_id=forecast_id, start=target, end=target + HOUR, lead_hours=(target - origin) / HOUR,
                hours_after_official=after, status=status, eur_mwh=eur, dkk_kwh=dkk,
                p10=bounds[0], p50=bounds[1], p90=bounds[2], weekly_level=None,
                seasonal_level=price_level(eur, seasonal.get(target.astimezone(COPENHAGEN).month)),
                quality=quality, input_ids=input_ids, _lead_key=str(lead),
            ))
        summary = forecast_summary(pending, artifact, start)
        for point in pending:
            point.pop("_lead_key")
            point["weekly_level"] = price_level(point["eur_mwh"], summary["weekly_thresholds_eur_mwh"])
        inputs = {
            "schema": 1, "feature_names": FEATURE_NAMES, "eur_dkk": cfg.eur_dkk,
            "seasonal_month_thresholds_eur_mwh": {str(k): v for k, v in seasonal.items()},
            "release_basis": "native_prices_observed_in_system", "official_until": official_until,
            "missing_price_hours": sum(p["status"] == "missing" for p in pending),
        }
        if not uses_price_baseline:
            inputs["weather_alignment"] = alignment
        if kind == RECENT_BASELINE:
            inputs["recent_price_days"] = {day.day.isoformat(): list(day.price_ids) for day in recent_profile}
        if uses_weather:
            inputs.update(feature_names=model_features, weather_areas=WEATHER_AREAS,
                          calendar_version=CALENDAR_VERSION)
            if any(name in model_features for name in THERMAL_FEATURES):
                inputs["temperature_degree_hours"] = {"heating_base_c": HEATING_BASE_C, "cooling_base_c": COOLING_BASE_C}
        if kind == COUPLED_MODEL:
            inputs["de_stage_trained_as_of"] = artifact["de_stage_trained_as_of"]
        run = dict(
            id=forecast_id, cycle_id=cycle, area="DK1", model_version=version["version"], created_at=origin,
            anchor=anchor, start=start, end=end, resolution_minutes=60, is_champion=version["version"] == selected,
            inputs=inputs, summary=summary,
        )
        requests.append((run, pending))
    if not any(r["is_champion"] for r, _ in requests):
        fallback = next(r for r, _ in reversed(requests) if r["model_version"].startswith("baseline-"))
        fallback["is_champion"] = True
        fallback["inputs"]["champion_unavailable"] = selected
        selected = fallback["model_version"]
    with engine.begin() as conn:
        for run, pending in requests:
            conn.execute(runs.insert().values(**jsonable_run(run)))
            conn.execute(points.insert(), pending)
            insert_once(conn, battery_plans, plan_rows(run["id"], pending))
    return {"cycle": cycle, "forecast_ids": [r["id"] for r, _ in requests], "anchor": jsonable(anchor),
            "official_hours": len(official), "champion": selected, "unavailable_models": unavailable,
            "missing_hours": next(r["inputs"]["missing_price_hours"] for r, _ in requests if r["is_champion"])}


def jsonable_run(run):
    return {**run, "inputs": jsonable(run["inputs"])}
