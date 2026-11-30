from collections import defaultdict
from math import sqrt
from statistics import mean

from sqlalchemy import and_, select

from .battery import score_battery_pending
from .db import insert_once
from .features import PriceBook
from .schema import models, points, runs, scores
from .timebase import COPENHAGEN, DAY, local_hours, utc, utcnow

LEAD_DAYS = (1, 2, 3, 5, 7)


def score_pending(engine, *, batch_size=50_000):
    result = score_prices_pending(engine, batch_size=batch_size)
    return {**result, "battery_matched": score_battery_pending(engine)}


def score_prices_pending(engine, *, batch_size):
    timestamp = utcnow()
    relation = points.outerjoin(scores, and_(points.c.forecast_id == scores.c.forecast_id,
                                              points.c.start == scores.c.start))
    with engine.begin() as conn:
        # Look only as far forward as the newest published price; preserve missing gaps for later refreshes.
        from sqlalchemy import func
        from .schema import prices
        latest = conn.scalar(select(func.max(prices.c.start)).where(prices.c.area == "DK1"))
        if latest is None:
            return {"matched": 0}
        due = conn.execute(select(points).select_from(relation).where(
            points.c.status == "predicted", points.c.lead_hours > 0, points.c.start <= latest,
            scores.c.forecast_id.is_(None),
        ).order_by(points.c.start.desc()).limit(batch_size)).mappings().all()
        if not due:
            return {"matched": 0}
        start = utc(due[-1]["start"], assume_utc=True)
        end = max(utc(p["end"], assume_utc=True) for p in due)
        book = PriceBook.load(conn, start, end, timestamp, ["DK1"])
        matched = []
        for row in due:
            start = utc(row["start"], assume_utc=True)
            actual = book.hour("DK1", start, timestamp)
            if actual is None:
                continue
            bounds = [row[k] for k in ("p10", "p50", "p90")]
            bounded = all(p is not None for p in bounds)
            losses = {str(q): max(q * (actual.eur - p), (q - 1) * (actual.eur - p))
                      for q, p in zip((.1, .5, .9), bounds)} if bounded else None
            matched.append(dict(forecast_id=row["forecast_id"], start=start, evaluated_at=timestamp,
                                actual_eur_mwh=actual.eur, actual_price_ids=list(actual.ids),
                                error=row["eur_mwh"] - actual.eur,
                                covered=bounds[0] <= actual.eur <= bounds[-1] if bounded else None,
                                pinball=losses))
        insert_once(conn, scores, matched)
    return {"matched": len(matched), "scanned": len(due)}


def aggregate(rows):
    if not rows:
        return {"n": 0, "mae": None, "rmse": None, "p10_p90_coverage": None,
                "p10_p90_n": 0, "pinball": None, "large_errors": 0}
    errors = [r["error"] for r in rows]
    coverage = [r["covered"] for r in rows if r["covered"] is not None]
    pinball = [r["pinball"] for r in rows if r["pinball"]]
    return {"n": len(rows), "mae": mean(abs(e) for e in errors),
            "rmse": sqrt(mean(e**2 for e in errors)), "large_errors": sum(abs(e) >= 100 for e in errors),
            "p10_p90_n": len(coverage), "p10_p90_coverage": mean(coverage) if coverage else None,
            "pinball": {q: mean(r[q] for r in pinball) for q in ("0.1", "0.5", "0.9")} if pinball else None}


def daily_accuracy(conn, forecast_ids, cap=180):
    if not forecast_ids:
        return {"rank_pairs": 0, "complete_runs": 0, "pair_probability_n": 0}
    latest = conn.execute(select(runs.c.id, runs.c.summary).where(runs.c.id.in_(forecast_ids))
                          .order_by(runs.c.created_at.desc()).limit(cap)).mappings().all()
    actual, predicted = defaultdict(list), defaultdict(list)
    for record in conn.execute(select(scores.c.forecast_id, scores.c.start, scores.c.actual_eur_mwh,
                                      points.c.eur_mwh).join(
        points, and_(scores.c.forecast_id == points.c.forecast_id, scores.c.start == points.c.start)
    ).where(scores.c.forecast_id.in_([r["id"] for r in latest]))).mappings():
        delivery = utc(record["start"], assume_utc=True)
        day = delivery.astimezone(COPENHAGEN).date().isoformat()
        key = record["forecast_id"], day
        actual[key].append(record["actual_eur_mwh"])
        predicted[key].append(record["eur_mwh"])
    rank, cheap_hits, expensive_hits, prob = [], [], [], []
    for run in latest:
        eligible = {}
        rank_days = [d for d in run["summary"].get("daily", []) if d["complete"] and d["official_hours"] == 0]
        for day in rank_days:
            key = run["id"], day["day"]
            if len(actual[key]) == day["expected_hours"]:
                eligible[day["day"]] = (mean(predicted[key]), mean(actual[key]))
        if len(rank_days) == len(eligible) and len(eligible) >= 2:
            for index, pos in enumerate((min, max)):
                hit = pos(eligible, key=lambda d: eligible[d][0]) == pos(eligible, key=lambda d: eligible[d][1])
                (cheap_hits if index == 0 else expensive_hits).append(hit)
        days = list(eligible)
        for i, day in enumerate(days):
            for other in days[i + 1:]:
                ap, ay = eligible[day]
                bp, by = eligible[other]
                if ay != by:
                    rank.append(float((ap < bp) == (ay < by)) if ap != bp else .5)
        for pair in run["summary"].get("day_comparisons", []):
            if pair["a"] in eligible and pair["b"] in eligible:
                truth = eligible[pair["a"]][1] < eligible[pair["b"]][1]
                prob.append((pair["p_a_cheaper"] - truth) ** 2)
    return {"rank_pairs": len(rank), "rank_accuracy": mean(rank) if rank else None,
            "complete_runs": len(cheap_hits), "cheapest_hit_rate": mean(cheap_hits) if cheap_hits else None,
            "most_expensive_hit_rate": mean(expensive_hits) if expensive_hits else None,
            "pair_probability_n": len(prob), "pair_brier": mean(prob) if prob else None}


def accuracy(conn, days=30, model=None, lead_day=None, *, now=None):
    end = now or utcnow()
    relation = scores.join(runs, runs.c.id == scores.c.forecast_id).join(
        points, and_(points.c.forecast_id == scores.c.forecast_id, points.c.start == scores.c.start)
    ).join(models, models.c.version == runs.c.model_version)
    query = select(scores, runs.c.model_version, models.c.model_id, points.c.lead_hours).select_from(
        relation).where(scores.c.start >= end - days * DAY, scores.c.start < end)
    if model:
        query = query.where((runs.c.model_version == model) | (models.c.model_id == model))
    if lead_day is not None:
        target = lead_day * 24
        query = query.where(points.c.lead_hours.between(target - 3, target + 3))
    grouped, timeline, best, forecast_ids = defaultdict(list), defaultdict(list), {}, set()
    for row in conn.execute(query.order_by(scores.c.start, scores.c.forecast_id)).mappings():
        forecast_ids.add(row["forecast_id"])
        if lead_day is not None:
            key = row["start"], row["model_version"]
            if key not in best or abs(row["lead_hours"] - target) < abs(best[key]["lead_hours"] - target):
                best[key] = row
            continue
        grouped[row["model_version"]].append(row)
    if lead_day is not None:
        for row in best.values():
            grouped[row["model_version"]].append(row)
    stats = []
    by_lead = defaultdict(list)
    for version, rows in grouped.items():
        stats.append({"version": version, "model_id": rows[0]["model_id"], **aggregate(rows)})
        for row in rows:
            day = utc(row["start"], assume_utc=True).astimezone(COPENHAGEN).date().isoformat()
            timeline[day, version].append(row)
            band = min(9, int(row["lead_hours"] // 24))
            by_lead[version, band].append(row)
    return {
        "by_version": stats, "lead_day": lead_day, "lead_tolerance_hours": 3 if lead_day is not None else None,
        "large_error_threshold_eur_mwh": 100, "delivery_days": days,
        "by_lead_band": [{"version": ver, "start_hours": band * 24, **aggregate(group)}
                         for (ver, band), group in sorted(by_lead.items())],
        "timeline": [{"day": day, "version": ver, **aggregate(group)}
                     for (day, ver), group in sorted(timeline.items())],
        "daily": daily_accuracy(conn, forecast_ids) if lead_day is None else None,
    }
