from collections import defaultdict
from datetime import datetime, time
import json
import logging
from uuid import uuid4

import lightgbm as lgb
import numpy as np
from sqlalchemy import select

from .baselines import (
    LONG_WEIGHT, PROFILE_DAYS, RECENT_BASELINE, RECENT_DAYS, SHORT_WEIGHT,
    recent_days, recent_prediction,
)
from .coupling import (
    COUPLED_FEATURES, COUPLED_MODEL, DE_BOOST_ROUNDS, DE_FEATURES, DE_REFIT_DAYS, DE_WINDOW_DAYS,
    charging_regret, coupled_prediction, crossfit_de, fit_de_stage, german_sample,
)
from .db import digest, jsonable
from .features import FEATURE_NAMES, MAX_LEAD, NEWS_FEATURE, PriceBook, SignalBook, feature_row
from .germany import (
    COOLING_BASE_C, GERMANY_FEATURES, GERMANY_MODEL, GERMANY_RAW_TEMPERATURE_FEATURES,
    HEATING_BASE_C, MIN_FIT_ORIGINS, MIN_TEST_ORIGINS, WEATHER_OFFSET, germany_prediction, germany_row,
)
from .intelligence import load_news, news_as_of, score_news
from .market_calendar import CALENDAR_VERSION
from .schema import champion, models, promotions
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, utc, utcnow
from .weather_time import DELIVERY_HOUR, SOURCE_HOUR

log = logging.getLogger(__name__)
MIN_ROWS = 350
CAL_DAYS = 28
TEST_DAYS = 21
GAP_DAYS = 10
MIN_HOLDOUT_COVERAGE = .70
MAX_HOLDOUT_COVERAGE = .90


def file_content(config, model):
    return json.loads((config.artifact_dir / model["artifact"]).read_text(encoding="utf-8")) if model["artifact"] else {}


def get_booster(artifact):
    return lgb.Booster(model_str=artifact["booster"]) if "booster" in artifact else None


def model_prediction(booster, model_id, values, baseline, threads, news=None):
    if model_id in ("baseline", RECENT_BASELINE):
        return np.asarray(baseline, dtype=float)
    matrix = np.asarray(values, dtype=float)
    if model_id == "lightgbm-news":
        matrix = np.column_stack((matrix, np.asarray(news, dtype=float)))
    return booster.predict(matrix, num_threads=threads)


def lead_bin(lead):
    return min(8, max(0, int(lead) // 24))


def calibration(predicted, split):
    errors = defaultdict(list)
    blocks = defaultdict(dict)
    for estimate, row in zip(predicted, split, strict=True):
        if not np.isfinite(estimate):
            continue
        origin, lead, _, actual, _, _ = row
        residual = float(actual - estimate)
        errors[lead_bin(lead)].append(residual)
        blocks[origin.isoformat()][str(lead)] = residual
    return {
        "bins": {str(k): {"n": len(v), "offsets": np.quantile(v, [.1, .5, .9]).tolist()}
                 for k, v in errors.items() if len(v) >= 100},
        "blocks": list(blocks.values()),
    }


def interval(estimate, lead, calibrator, *, released_only=False):
    bucket = calibrator.get("bins", {}).get(str(lead_bin(lead)))
    if not bucket or (released_only and not bucket.get("released")):
        return [None, None, None]
    return [estimate + p for p in bucket["offsets"]]


def assess_interval_release(calibrator, holdout):
    output = {}
    for key, bin_ in calibrator["bins"].items():
        result = holdout.get("by_lead_day", {}).get(key, {})
        coverage = result.get("p10_p90_coverage")
        n = result.get("p10_p90_n", 0)
        decision = {
            "calibration_n": bin_["n"], "holdout_n": n, "holdout_coverage": coverage,
            "released": n >= 100 and coverage is not None and MIN_HOLDOUT_COVERAGE <= coverage <= MAX_HOLDOUT_COVERAGE,
        }
        bin_.update(decision)
        output[key] = decision
    return output


def metrics(predictions, rows, calibrator=None):
    if not rows:
        return {"n": 0}
    grouped, all_errors = defaultdict(list), []
    for p, row in zip(predictions, rows, strict=True):
        if not np.isfinite(p):
            continue
        _, lead, _, target, _, _ = row
        error = float(p - target)
        record = (error, interval(float(p), lead, calibrator or {}), target)
        grouped[lead_bin(lead)].append(record)
        all_errors.append(record)

    def stats(values):
        if not values:
            return {"n": 0}
        errors = np.asarray([x[0] for x in values])
        bounded = [(bounds, actual) for _, bounds, actual in values if bounds[0] is not None]
        pinball = {}
        for idx, q in enumerate((.1, .5, .9)):
            losses = [max(q * (y - bounds[idx]), (q - 1) * (y - bounds[idx])) for bounds, y in bounded]
            pinball[str(q)] = float(np.mean(losses)) if losses else None
        return {
            "n": len(values), "mae": float(np.mean(abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "large_errors": int(np.sum(abs(errors) >= 100)),
            "p10_p90_n": len(bounded),
            "p10_p90_coverage": (sum(b[0] <= y <= b[2] for b, y in bounded) / len(bounded)
                                 if bounded else None),
            "pinball": pinball,
        }
    return {**stats(all_errors), "by_lead_day": {str(k): stats(v) for k, v in sorted(grouped.items())}}


def build_splits(config, book, sb, as_of, events):
    last_day = as_of.astimezone(COPENHAGEN).date()
    test_start = last_day - (TEST_DAYS + GAP_DAYS) * DAY
    calibration_start = test_start - (CAL_DAYS + GAP_DAYS) * DAY
    first = last_day - config.training_days * DAY
    buckets = {"fit": [], "calibration": [], "test": []}
    day = first
    while day < last_day - GAP_DAYS * DAY:
        origin = datetime.combine(day, time(14), COPENHAGEN).astimezone(as_of.tzinfo)
        if day < calibration_start - GAP_DAYS * DAY:
            bucket = "fit"
            label_cutoff = datetime.combine(calibration_start, time(0), COPENHAGEN)
        elif calibration_start <= day < test_start - GAP_DAYS * DAY:
            bucket = "calibration"
            label_cutoff = datetime.combine(test_start, time(0), COPENHAGEN)
        elif day >= test_start:
            bucket = "test"
            label_cutoff = as_of
        else:
            day += DAY
            continue

        as_of_news = news_as_of(events, origin)
        for lead in range(1, MAX_LEAD + 1):
            target = floor_hour(origin) + lead * HOUR
            if target + HOUR > utc(label_cutoff) or book.has_delivery(target, origin):
                continue
            actual = book.hour("DK1", target, utc(label_cutoff), config.training_price_proxy)
            if actual is None:
                continue
            features, baseline, _, _ = feature_row(book, sb, origin, target, config.training_price_proxy)
            if baseline is None:
                continue
            news, _ = score_news(as_of_news, target)
            buckets[bucket].append((origin, lead, features, actual.eur, baseline, news))
        day += DAY
    return buckets, jsonable({"first_day": first, "calibration_start": calibration_start, "test_start": test_start})


def predict_split(booster, kind, rows, threads, *, profiles=None):
    if not rows:
        return np.empty(0)
    estimates = [r[4] for r in rows]
    if kind == RECENT_BASELINE:
        estimates = [recent_prediction(profiles[origin], baseline, origin, origin + lead * HOUR)[0]
                     for origin, lead, _, _, baseline, _ in rows]
    return model_prediction(booster, kind, [r[2] for r in rows], estimates, threads, [r[5] for r in rows])


def fit_booster(rows, params, with_news=False):
    matrix = np.asarray([r[2] for r in rows], dtype=float)
    fields = list(FEATURE_NAMES)
    if with_news:
        matrix = np.column_stack((matrix, np.asarray([r[5] for r in rows], dtype=float)))
        fields.append(NEWS_FEATURE)
    dataset = lgb.Dataset(matrix, label=np.asarray([r[3] for r in rows]), feature_name=fields)
    return lgb.train(params, dataset, num_boost_round=240)


def germany_training_inputs(rows, book, signal_book, cfg):
    return [germany_row(book, signal_book, row[0], row[0] + row[1] * HOUR, row[2], cfg.training_price_proxy)
            for row in rows]


def evaluate_coupling(book, fit, cal, test, inputs, weather_model, as_of, cfg, params):
    phases = {"fit": fit, "calibration": cal, "test": test}
    samples = []
    for name, rows in phases.items():
        samples.extend(
            german_sample(book, row[0], row[0] + row[1] * HOUR, values, cfg.training_price_proxy)
            for row, (values, _, _) in zip(rows, inputs[name], strict=True)
        )
    de_params = {**params, "feature_fraction": 1.0}
    german_predictions, cutoffs = crossfit_de(book, samples, cfg.training_price_proxy, de_params, cfg.model_threads)
    quotes = {}
    start = 0
    for name, rows in phases.items():
        quotes[name] = german_predictions[start:start + len(rows)]
        start += len(rows)
    support = {
        name: np.asarray([weather and quote.value is not None
                          for (_, weather, _), quote in zip(inputs[name], quotes[name], strict=True)], dtype=bool)
        for name in phases
    }
    fit_mask = np.asarray([quote.value is not None for quote in quotes["fit"]], dtype=bool)
    origins = {
        name: len({row[0] for row, available in zip(rows, support[name], strict=True) if available})
        for name, rows in phases.items()
    }
    if origins["fit"] < MIN_FIT_ORIGINS or min(origins["calibration"], origins["test"]) < MIN_TEST_ORIGINS:
        return None, {"state": "insufficient_coupled_data", "origins": origins}
    production_stage = fit_de_stage(book, samples, as_of, cfg.training_price_proxy, de_params)
    if production_stage is None:
        return None, {"state": "insufficient_de_training_data"}

    matrix = np.asarray([values for (values, _, _), available in zip(inputs["fit"], fit_mask, strict=True)
                         if available], dtype=float)
    de_column = [quote.value for quote in quotes["fit"] if quote.value is not None]
    labels = np.asarray([row[3] - row[4] for row, available in zip(fit, fit_mask, strict=True) if available])
    weights = np.asarray([1.0 if weather else .5
                          for (_, weather, _), available in zip(inputs["fit"], fit_mask, strict=True) if available])
    dk_params = {**params, "feature_fraction": 1.0}
    control = lgb.train(dk_params, lgb.Dataset(matrix, label=labels, weight=weights,
                                               feature_name=list(GERMANY_FEATURES)), num_boost_round=160)
    coupled = lgb.train(dk_params, lgb.Dataset(np.column_stack((matrix, de_column)), label=labels, weight=weights,
                                               feature_name=list(COUPLED_FEATURES)), num_boost_round=160)

    def compare(name):
        values = [row[0] for row in inputs[name]]
        baseline = [row[4] for row in phases[name]]
        weather = [row[1] for row in inputs[name]]
        current = germany_prediction(weather_model, values, baseline, weather, cfg.model_threads)
        predictions = coupled_prediction(coupled, values, baseline, weather, quotes[name], current, cfg.model_threads)
        return predictions, current

    cal_predictions, _ = compare("calibration")
    calibrator = calibration(cal_predictions, cal)
    forecasts, weather_only = compare("test")
    mask = support["test"]
    matched = [row for row, eligible in zip(test, mask, strict=True) if eligible]
    matched_values = [values for (values, _, _), eligible in zip(inputs["test"], mask, strict=True) if eligible]
    baseline = [row[4] for row in matched]
    control_forecasts = germany_prediction(control, matched_values, baseline, [True] * len(matched), cfg.model_threads)
    scores = {"with_de_forecast": forecasts[mask], "matched_without_de_forecast": control_forecasts,
              "weather_model": weather_only[mask], "baseline": baseline}
    report = metrics(forecasts, test, calibrator)
    report["interval_release"] = assess_interval_release(calibrator, report)
    report.update(
        state="ok", promotion="shadow_only", origins=origins,
        matched_hours={name: int(np.sum(mask_)) for name, mask_ in support.items()},
        de_stage_refits=[cutoff.isoformat() for cutoff in cutoffs],
        de_stage_inputs={status: sum(quote.status == status for quote, eligible in zip(quotes["test"], mask, strict=True)
                                     if eligible) for status in ("forecast", "official")},
        matched_scores={name: {"mae": metrics(values, matched)["mae"], "charging": charging_regret(values, matched)}
                        for name, values in scores.items()},
    )
    artifact = {
        "calibration": calibrator, "booster": coupled.model_to_string(),
        "weather_booster": weather_model.model_to_string(), "de_stage_booster": production_stage.model_to_string(),
        "de_stage_trained_as_of": as_of.isoformat(), "parameters": dk_params, "de_stage_parameters": de_params,
    }
    return artifact, report


def evaluate_germany(splits, book, signal_book, cfg, as_of, params):
    if not cfg.weather_enabled:
        return None, {"state": "disabled"}
    if not any(area == "DE_NORTH" and name == "temperature_2m" and kind == "forecast"
               for name, area, _, kind in signal_book.timelines):
        return None, {"state": "insufficient_archived_weather"}
    start = as_of - min(cfg.training_days, 450) * DAY
    fit = [row for row in splits["fit"] if row[0] >= start]
    cal, test = splits["calibration"], splits["test"]
    inputs = {name: germany_training_inputs(rows, book, signal_book, cfg)
              for name, rows in (("fit", fit), ("calibration", cal), ("test", test))}
    counts = {name: sum(supported for _, supported, _ in data) for name, data in inputs.items()}
    origins = {name: len({row[0] for row, (_, supported, _) in zip(rows, inputs[name], strict=True) if supported})
               for name, rows in (("fit", fit), ("calibration", cal), ("test", test))}
    if origins["fit"] < MIN_FIT_ORIGINS or min(origins["calibration"], origins["test"]) < MIN_TEST_ORIGINS:
        return None, {"state": "insufficient_archived_weather", "weather_hours": counts, "weather_origins": origins}

    matrix = np.asarray([values for values, _, _ in inputs["fit"]], dtype=float)
    labels = np.asarray([row[3] - row[4] for row in fit])
    weights = np.asarray([1.0 if supported else .5 for _, supported, _ in inputs["fit"]])
    # Older as-of prices teach the calendar effect even where archived weather is absent.
    weather_params = {**params, "objective": "regression_l1", "min_data_in_leaf": 80,
                      "num_leaves": 23, "feature_fraction": .9}
    model = lgb.train(weather_params, lgb.Dataset(matrix, label=labels, weight=weights,
                                                 feature_name=list(GERMANY_FEATURES)),
                      num_boost_round=160)
    control_matrix = matrix.copy()
    control_matrix[:, WEATHER_OFFSET:] = np.nan
    control = lgb.train(weather_params, lgb.Dataset(control_matrix, label=labels, weight=weights,
                                                   feature_name=list(GERMANY_FEATURES)), num_boost_round=160)
    raw_features = GERMANY_RAW_TEMPERATURE_FEATURES
    raw_temperature = lgb.train(
        weather_params,
        lgb.Dataset(matrix[:, :len(raw_features)], label=labels, weight=weights, feature_name=list(raw_features)),
        num_boost_round=160,
    )

    def predict(booster, rows, inputs_, *, without_weather=False):
        return germany_prediction(
            booster, [row[0] for row in inputs_], [row[4] for row in rows],
            [row[1] for row in inputs_], cfg.model_threads, without_weather=without_weather,
        )

    cal_result = calibration(predict(model, cal, inputs["calibration"]), cal)
    test_result = predict(model, test, inputs["test"])
    report = metrics(test_result, test, cal_result)
    report["interval_release"] = assess_interval_release(cal_result, report)
    mask = np.asarray([row[1] for row in inputs["test"]], dtype=bool)
    matched = [row for row, supported in zip(test, mask, strict=True) if supported]
    control_result = predict(control, test, inputs["test"], without_weather=True)
    raw_temperature_result = predict(raw_temperature, test, inputs["test"])
    weather_mae = metrics(test_result[mask], matched)["mae"]
    control_mae = metrics(control_result[mask], matched)["mae"]
    raw_temperature_mae = metrics(raw_temperature_result[mask], matched)["mae"]
    thermal_inputs = np.asarray([fields[len(raw_features):] for fields, _, _ in inputs["test"]], dtype=float)
    report.update({
        "state": "ok", "promotion": "shadow_only", "weather_hours": counts, "weather_origins": origins,
        "calendar_fit_hours": {
            field: int(np.count_nonzero(matrix[:, GERMANY_FEATURES.index(field)]))
            for field in ("de_weekend", "de_public_holiday", "de_north_regional_holiday", "de_nrw_regional_holiday",
                          "de_possible_bridge_day", "de_christmas_new_year_period", "dk_public_holiday")
        },
        "weather_ablation": {
            "hours": len(matched), "with_weather_mae": weather_mae, "without_weather_mae": control_mae,
            "baseline_mae": metrics([row[4] for row in matched], matched)["mae"],
            "improved": weather_mae < control_mae,
        },
        "temperature_ablation": {
            "hours": len(matched),
            "raw_temperature_mae": raw_temperature_mae,
            "with_degree_hours_mae": weather_mae,
            "heating_hours": int(np.sum(mask & np.any(thermal_inputs[:, ::2] > 0, axis=1))),
            "cooling_hours": int(np.sum(mask & np.any(thermal_inputs[:, 1::2] > 0, axis=1))),
        },
    })
    supported_matrix = {name: np.asarray([values for values, supported, _ in data if supported], dtype=float)
                        for name, data in inputs.items()}
    report["feature_coverage_percent"] = {
        name: {field: round(float(np.isfinite(column).mean()) * 100)
               for field, column in zip(GERMANY_FEATURES, values.T, strict=True)}
        for name, values in supported_matrix.items()
    }
    coupled_artifact, coupled_report = evaluate_coupling(book, fit, cal, test, inputs, model, as_of, cfg, weather_params)
    report["coupling"] = coupled_report
    return {"calibration": cal_result, "booster": model.model_to_string(), "parameters": weather_params,
            "coupled": coupled_artifact}, report


def write_artifact(config, ident, artifact):
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    path = config.artifact_dir / f"{ident}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)
    return path.name


def train(engine, config, *, cutoff=None, publish=True):
    as_of = utc(cutoff or utcnow())
    with engine.connect() as conn:
        book = PriceBook.load(conn, floor_hour(as_of) - (config.training_days + 35) * DAY, as_of, utcnow(), config.area_list)
        signal_days = min(config.training_days + 35, max(config.weather_archive_days + 35, 180))
        sb = SignalBook.load(conn, floor_hour(as_of) - signal_days * DAY, as_of, utcnow(), training=True)
        news_events = load_news(conn, as_of - (config.training_days + 7) * DAY, as_of)
        incumbent = conn.execute(select(models).join(champion, champion.c.version == models.c.version)
                                 .where(champion.c.area == "DK1")).mappings().one_or_none()
    splits, boundaries = build_splits(config, book, sb, as_of, news_events)
    counts = {key: len(val) for key, val in splits.items()}
    windows = {key: len({row[0] for row in val}) for key, val in splits.items()}
    if min(counts.values()) < MIN_ROWS or min(windows.values()) < 7:
        return {"state": "insufficient_data", "rows": counts, "origins": windows, "boundaries": boundaries}

    params = dict(objective="regression", metric="l1", learning_rate=.045, num_leaves=31,
                  min_data_in_leaf=100, feature_fraction=.86, seed=17,
                  num_threads=config.model_threads, deterministic=True, force_col_wise=True, verbosity=-1)
    boosters = {"baseline": None, RECENT_BASELINE: None, "lightgbm": fit_booster(splits["fit"], params)}
    paired_counts = {key: sum(row[5] is not None and row[5] != 0 for row in rows) for key, rows in splits.items()}
    paired_origins = {key: len({row[0] for row in rows if row[5] is not None and row[5] != 0})
                      for key, rows in splits.items()}
    if paired_origins["fit"] >= 14 and paired_origins["test"] >= 7:
        boosters["lightgbm-news"] = fit_booster(splits["fit"], params, with_news=True)
    test = splits["test"]
    calibration_rows = splits["calibration"]
    profiles = {origin: recent_days(book, origin, config.training_price_proxy)
                for origin in {r[0] for r in (*calibration_rows, *test)}}
    paired_test = [row for row in test if row[5] is not None and row[5] != 0]
    report = {}
    artifacts = {}
    if cutoff or not publish:
        as_of_model_time = as_of
    else:
        as_of_model_time = utcnow()
    for model_id, booster in boosters.items():
        cal_predictions = predict_split(booster, model_id, calibration_rows, config.model_threads, profiles=profiles)
        cal = calibration(cal_predictions, calibration_rows)
        test_predictions = predict_split(booster, model_id, test, config.model_threads, profiles=profiles)
        report[model_id] = metrics(test_predictions, test, cal)
        report[model_id]["interval_release"] = assess_interval_release(cal, report[model_id])
        if model_id in ("lightgbm", "lightgbm-news") and paired_test:
            report[model_id]["news_active_subset"] = metrics(
                predict_split(booster, model_id, paired_test, config.model_threads), paired_test, cal)
        artifacts[model_id] = {"calibration": cal}
        if booster:
            artifacts[model_id]["booster"] = booster.model_to_string()

    # The newer-price model runs in parallel until its prospective price and ranking metrics are available.
    report[RECENT_BASELINE]["promotion"] = "shadow_only"
    germany_artifact, germany_report = evaluate_germany(splits, book, sb, config, as_of, params)
    coupling_report = germany_report.pop("coupling", {"state": "requires_archived_weather"})
    coupled_artifact = germany_artifact.pop("coupled", None) if germany_artifact else None
    if germany_artifact:
        report[GERMANY_MODEL] = germany_report
        artifacts[GERMANY_MODEL] = germany_artifact
    if coupled_artifact:
        report[COUPLED_MODEL] = coupling_report
        artifacts[COUPLED_MODEL] = coupled_artifact
    selection = "baseline" if report["baseline"]["mae"] <= report["lightgbm"]["mae"] else "lightgbm"
    paired = {"state": "insufficient_data", "rows": paired_counts, "origins": paired_origins}
    if "lightgbm-news" in report:
        without = report["lightgbm"]["news_active_subset"]["mae"]
        with_news = report["lightgbm-news"]["news_active_subset"]["mae"]
        beats = with_news < without
        paired.update(state="improved" if beats else "no_improvement", without_mae=without, with_mae=with_news)
        if beats and selection == "lightgbm" and report["lightgbm-news"]["mae"] < report["lightgbm"]["mae"]:
            selection = "lightgbm-news"

    incumbent_metrics = None
    if incumbent and incumbent["model_id"] not in ("baseline", GERMANY_MODEL, COUPLED_MODEL):
        prior_cutoff = incumbent["parameters"].get("fit_labels_known_before")
        holdout = min(r[0] for r in test)
        if prior_cutoff and utc(prior_cutoff) <= holdout:
            incumbent_artifact = file_content(config, incumbent)
            incumbent_test = test
            alignment = incumbent["parameters"].get("weather_alignment", SOURCE_HOUR)
            if alignment != sb.weather_alignment:
                # Score the incumbent on exactly these targets using its original feature definition.
                view = sb.with_weather_alignment(alignment)
                incumbent_test = [
                    (origin, lead, feature_row(book, view, origin, origin + lead * HOUR,
                                              config.training_price_proxy)[0], price, baseline, news)
                    for origin, lead, _, price, baseline, news in test
                ]
            incumbent_metrics = metrics(predict_split(get_booster(incumbent_artifact), incumbent["model_id"],
                                                     incumbent_test, config.model_threads, profiles=profiles), test)
        if incumbent_metrics is None or incumbent_metrics["mae"] <= report[selection]["mae"]:
            selection = "incumbent"
    feature_coverage = {
        key: {name: int(round(np.isfinite(column).mean() * 100))
              for name, column in zip(FEATURE_NAMES, np.asarray([r[2] for r in rows], dtype=float).T)}
        for key, rows in splits.items()
    }
    result = dict(rows=counts, origins=windows, boundaries=boundaries, scores=report, news_ablation=paired,
                  germany_weather=germany_report, germany_coupling=coupling_report,
                  feature_coverage_percent=feature_coverage,
                  selected=selection, incumbent=incumbent_metrics, state="ok",
                  availability="historical_price_proxy" if config.training_price_proxy else "first_seen_only")
    if not publish:
        return result

    manifest = {
        "weather_alignment": DELIVERY_HOUR,
        "price_revision_hash": digest(book.ids), "signal_revision_hash": digest(sb.ids),
        "price_revision_max_id": max(book.ids, default=None),
        "signal_revision_max_id": max(sb.ids, default=None),
        "event_ids": [r["id"] for r in news_events],
        "dataset_cutoff": jsonable(as_of), "training_days": config.training_days,
        "fit_labels_known_before": jsonable(datetime.combine(
            datetime.fromisoformat(boundaries["calibration_start"]).date(), time(0), COPENHAGEN
        )),
        "availability_mode": result["availability"], "feature_coverage_percent": feature_coverage,
        "features": FEATURE_NAMES, "boundaries": boundaries, "origin_local_time": "14:00",
        "max_lead_hours": MAX_LEAD, "train_rounds": 240, "parameters": params,
    }
    version_ids = {kind: f"{kind}-{uuid4().hex[:16]}" for kind in artifacts}
    recent_parameters = {
        "method": "seasonal_median_blended_with_recent_daily_level_and_hourly_profile",
        "recent_days": RECENT_DAYS, "profile_days": PROFILE_DAYS,
        "short_weight": SHORT_WEIGHT, "long_weight": LONG_WEIGHT, "promotion": "shadow_only",
    }
    germany_parameters = {
        "method": "germany_weather_calendar_baseline_residual",
        "features": GERMANY_FEATURES, "calendar_version": CALENDAR_VERSION,
        "temperature_degree_hours": {"heating_base_c": HEATING_BASE_C, "cooling_base_c": COOLING_BASE_C},
        "train_rounds": 160, "parameters": germany_artifact["parameters"] if germany_artifact else {},
        "promotion": "shadow_only",
    }
    coupled_parameters = {
        **germany_parameters, "method": "de_lu_lightgbm_forecast_as_dk1_feature",
        "features": COUPLED_FEATURES, "parameters": coupled_artifact["parameters"] if coupled_artifact else {},
        "de_stage_features": DE_FEATURES, "de_stage_window_days": DE_WINDOW_DAYS,
        "de_stage_refit_days_in_replay": DE_REFIT_DAYS, "de_stage_train_rounds": DE_BOOST_ROUNDS,
        "de_stage_trained_as_of": coupled_artifact["de_stage_trained_as_of"] if coupled_artifact else None,
    }
    new_models = [
        dict(version=version_ids[kind], model_id=kind, created_at=as_of_model_time,
             artifact=write_artifact(config, version_ids[kind], artifact), parameters=jsonable({
                 **manifest, "features": [*FEATURE_NAMES, NEWS_FEATURE] if kind == "lightgbm-news" else FEATURE_NAMES,
                 **(recent_parameters if kind == RECENT_BASELINE else {}),
                 **(germany_parameters if kind == GERMANY_MODEL else {}),
                 **(coupled_parameters if kind == COUPLED_MODEL else {}),
             }), evaluation=jsonable({**report[kind], "news_ablation": paired}))
        for kind, artifact in artifacts.items()
    ]
    with engine.begin() as conn:
        conn.execute(models.insert(), new_models)
        if selection != "incumbent":
            previous = incumbent["version"] if incumbent else None
            conn.execute(champion.delete().where(champion.c.area == "DK1"))
            conn.execute(champion.insert().values(area="DK1", version=version_ids[selection], selected_at=as_of_model_time))
            conn.execute(promotions.insert().values(area="DK1", version=version_ids[selection],
                                                   previous_version=previous, selected_at=as_of_model_time,
                                                   reason=jsonable(result)))
    return {**result, "versions": version_ids}
