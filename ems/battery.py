from collections import defaultdict
from statistics import mean

from sqlalchemy import and_, func, select

from .db import digest, insert_once
from .schema import battery_plans, battery_scores, models, runs, scores
from .timebase import COPENHAGEN, DAY, HOUR, hours_between, local_hours, local_midnight, utc, utcnow

WINDOW_HOURS = 2
COMPARISON_MODELS = (
    "baseline", "baseline-recent", "lightgbm", "lightgbm-de-weather",
    "lightgbm-de-coupled", "lightgbm-restload-gas",
)


def window_prices(prices, width):
    return [mean(prices[i:i + width]) for i in range(len(prices) - width + 1)]


def best_cycle(windows, width):
    """Choose one ordered, non-overlapping cycle, or idle at zero spread."""
    best_charge = 0
    charge = discharge = None
    spread = 0.0
    for sell in range(width, len(windows)):
        if windows[sell - width] < windows[best_charge]:
            best_charge = sell - width
        candidate = windows[sell] - windows[best_charge]
        if candidate > spread:
            charge, discharge, spread = best_charge, sell, candidate
    return charge, discharge, spread


def plan_rows(forecast_id, forecast_points):
    by_day = defaultdict(list)
    for point in forecast_points:
        by_day[point["start"].astimezone(COPENHAGEN).date()].append(point)
    plans = []
    for day, rows in by_day.items():
        start, end = local_midnight(day), local_midnight(day + DAY)
        grid = list(hours_between(start, end))
        rows.sort(key=lambda row: row["start"])
        if [row["start"] for row in rows] != grid or any(
            row["status"] != "predicted" or row["lead_hours"] <= 0 or row["eur_mwh"] is None
            or row["end"] != row["start"] + HOUR or row["input_ids"].get("partial_official_prices")
            for row in rows
        ):
            continue
        windows = window_prices([row["eur_mwh"] for row in rows], WINDOW_HOURS)
        charge, discharge, spread = best_cycle(windows, WINDOW_HOURS)
        plans.append(dict(
            forecast_id=forecast_id, day=day, day_start=start, day_end=end, hours=len(grid),
            window_hours=WINDOW_HOURS, charge_start=grid[charge] if charge is not None else None,
            discharge_start=grid[discharge] if discharge is not None else None,
            peak_start=grid[max(range(len(windows)), key=windows.__getitem__)], expected_spread=spread,
        ))
    return plans


def plan_outcome(plan, rows, timestamp):
    start = utc(plan["day_start"], assume_utc=True)
    end = utc(plan["day_end"], assume_utc=True)
    if [utc(row["start"], assume_utc=True) for row in rows] != list(hours_between(start, end)):
        return None
    width = plan["window_hours"]
    actual = [row["actual_eur_mwh"] for row in rows]
    windows = window_prices(actual, width)

    def at(key):
        return windows[(utc(plan[key], assume_utc=True) - start) // HOUR]

    realized = at("discharge_start") - at("charge_start") if plan["charge_start"] is not None else 0.0
    _, _, ideal = best_cycle(windows, width)
    return dict(
        forecast_id=plan["forecast_id"], day=plan["day"], evaluated_at=timestamp,
        price_digest=digest(actual), mae=mean(abs(row["error"]) for row in rows),
        realized_spread=realized, ideal_spread=ideal, peak_miss=max(windows) - at("peak_start"),
    )


def score_battery_pending(engine, *, limit=500):
    timestamp = utcnow()
    with engine.begin() as conn:
        archived = battery_plans.outerjoin(battery_scores)
        score_count = select(func.count()).where(
            scores.c.forecast_id == battery_plans.c.forecast_id,
            scores.c.start >= battery_plans.c.day_start, scores.c.start < battery_plans.c.day_end,
        ).correlate(battery_plans).scalar_subquery()
        ready = select(battery_plans).select_from(archived).where(
            battery_scores.c.forecast_id.is_(None), score_count == battery_plans.c.hours,
        ).order_by(battery_plans.c.day, battery_plans.c.forecast_id).limit(limit).cte("ready_battery_plans")
        query = select(ready, scores.c.start, scores.c.actual_eur_mwh, scores.c.error).join(
            scores, and_(scores.c.forecast_id == ready.c.forecast_id, scores.c.start >= ready.c.day_start,
                         scores.c.start < ready.c.day_end)
        ).order_by(scores.c.start)
        grouped = defaultdict(list)
        for row in conn.execute(query).mappings():
            grouped[row["forecast_id"], row["day"]].append(row)
        outcomes = [plan_outcome(rows[0], rows, timestamp) for rows in grouped.values()]
        matched = [outcome for outcome in outcomes if outcome is not None]
        insert_once(conn, battery_scores, matched)
    return len(matched)


def decision(row):
    width = row["window_hours"] * HOUR

    def window(key):
        start = row[key]
        return {"start": start, "end": start + width} if start is not None else None

    realized = row["realized_spread"]
    return dict(
        forecast_id=row["forecast_id"], model_id=row["model_id"], model_version=row["model_version"],
        charge=window("charge_start"), discharge=window("discharge_start"), peak=window("peak_start"),
        expected_spread=row["expected_spread"], mae=row["mae"], realized_spread=realized,
        ideal_spread=row["ideal_spread"], peak_miss=row["peak_miss"], evaluated_at=row["evaluated_at"],
        missed_spread=row["ideal_spread"] - realized if realized is not None else None,
    )


def horizon_cycles(conn, days, now, lead_day):
    """Choose one issue per due delivery day independently of model availability or outcome."""
    first_issue = conn.scalar(select(runs.c.created_at).where(
        runs.c.area == "DK1", select(battery_plans.c.forecast_id).where(
            battery_plans.c.forecast_id == runs.c.id).exists(),
    ).order_by(runs.c.created_at).limit(1))
    if first_issue is None:
        return {}
    first_issue = utc(first_issue, assume_utc=True)
    today = now.astimezone(COPENHAGEN).date()
    targets = {}
    for offset in range(1 - days, lead_day + 1):
        day = today + offset * DAY
        target = local_midnight(day) - lead_day * DAY
        if first_issue <= target + 3 * HOUR <= now:
            targets[day] = target
    if not targets:
        return {}
    issues = conn.execute(select(runs.c.created_at, runs.c.cycle_id).distinct().where(
        runs.c.area == "DK1", runs.c.created_at >= max(first_issue, min(targets.values()) - 3 * HOUR),
        runs.c.created_at <= max(targets.values()) + 3 * HOUR,
    ))
    issues = [(utc(stamp, assume_utc=True), cycle) for stamp, cycle in issues]
    chosen = {}
    for day, target in targets.items():
        nearby = [(abs(stamp - target), stamp, cycle) for stamp, cycle in issues if abs(stamp - target) <= 3 * HOUR]
        chosen[day] = min(nearby)[1:] if nearby else (None, None)
    return chosen


def battery_report(conn, days, *, now=None, lead_day=None):
    now = now or utcnow()
    today = now.astimezone(COPENHAGEN).date()
    archive = battery_plans.outerjoin(battery_scores).join(runs).join(models)
    query = select(
        battery_plans, runs.c.cycle_id, runs.c.created_at, runs.c.model_version, models.c.model_id,
        battery_scores.c.evaluated_at, battery_scores.c.price_digest, battery_scores.c.mae,
        battery_scores.c.realized_spread, battery_scores.c.ideal_spread, battery_scores.c.peak_miss,
    ).select_from(archive).where(
        runs.c.area == "DK1", models.c.model_id.in_(COMPARISON_MODELS),
        battery_plans.c.day.between(today - days * DAY, today + 7 * DAY),
    ).order_by(battery_plans.c.day, runs.c.created_at.desc(), runs.c.cycle_id.desc(),
               runs.c.is_champion.desc(), models.c.created_at.desc(), runs.c.model_version.desc())
    fixed = horizon_cycles(conn, days, now, lead_day) if lead_day is not None else None
    if fixed is not None:
        query = query.where(runs.c.cycle_id.in_([cycle for _, cycle in fixed.values() if cycle]))
    cohorts = defaultdict(dict)
    for row in conn.execute(query).mappings():
        cohorts[row["day"], row["cycle_id"]].setdefault(row["model_id"], row)
    daily = {}
    if fixed is None:
        choices = [(day, cycle, next(iter(group.values()))["created_at"], group)
                   for (day, cycle), group in cohorts.items()]
    else:
        choices = [(day, cycle, stamp, cohorts.get((day, cycle), {})) for day, (stamp, cycle) in fixed.items()]
    for day, cycle_id, stamp, by_model in choices:
        missing = [model for model in COMPARISON_MODELS if model not in by_model]
        if day in daily or (fixed is None and missing):
            continue
        rows = [by_model[model] for model in COMPARISON_MODELS if model in by_model]
        digests = {row["price_digest"] for row in rows}
        status = "pending" if None in digests else "scored" if len(digests) == 1 else "different_actuals"
        if missing:
            status = "missing_plans" if cycle_id else "missing_cycle"
        daily[day] = dict(day=day, cycle_id=cycle_id, issued_at=stamp, hours=local_hours(day),
                          status=status, missing_models=missing, models=[decision(row) for row in rows])
    eligible = [entry for day, entry in daily.items() if fixed is None or day <= today]
    settled = [entry for entry in eligible if entry["status"] == "scored"][-days:]
    coverage = []
    if fixed is not None:
        for model in COMPARISON_MODELS:
            present = [row for entry in eligible for row in entry["models"] if row["model_id"] == model]
            coverage.append(dict(model_id=model, expected=len(eligible), delivered=len(present),
                                 evaluated=sum(row["evaluated_at"] is not None for row in present)))
    ranked = []
    if settled:
        for i, model_id in enumerate(COMPARISON_MODELS):
            decisions = [entry["models"][i] for entry in settled]
            ranked.append(dict(
                model_id=model_id, days=len(settled),
                mae=mean(row["mae"] for row in decisions),
                realized_spread=mean(row["realized_spread"] for row in decisions),
                missed_spread=mean(row["missed_spread"] for row in decisions),
                peak_miss=mean(row["peak_miss"] for row in decisions),
            ))
        ranked.sort(key=lambda row: (row["missed_spread"], row["peak_miss"], row["mae"]))
    return dict(area="DK1", unit="EUR/MWh", window_hours=WINDOW_HOURS, model_ids=COMPARISON_MODELS,
                scored_days=len(settled), ranking=ranked, lead_day=lead_day, coverage=coverage,
                days=[entry for entry in reversed(list(daily.values()))
                      if fixed is not None or entry["status"] != "scored" or entry in settled])
