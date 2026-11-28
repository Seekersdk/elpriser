"""Compare archived forecast runs with currently published spot prices."""

from sqlalchemy import select

from .features import PriceBook
from .schema import models, points, runs
from .timebase import COPENHAGEN, DAY, HOUR, hours_between, local_midnight, utc


def select_run(conn, area, issue_day, start, end, as_of, model):
    issue_start = local_midnight(issue_day)
    issue_end = local_midnight(issue_day + DAY)
    query = select(runs.c.id, runs.c.created_at, runs.c.model_version, models.c.model_id).join(
        models, models.c.version == runs.c.model_version).where(
        runs.c.area == area, runs.c.created_at >= issue_start, runs.c.created_at < issue_end,
        runs.c.created_at <= as_of, runs.c.start < end, runs.c.end > start,
    )
    if model:
        query = query.where((runs.c.model_version == model) | (models.c.model_id == model))
    else:
        query = query.where(runs.c.is_champion)
    return conn.execute(query.order_by(runs.c.created_at.desc(), runs.c.id.desc()).limit(1)).mappings().first()


def official_series(conn, area, start, end, as_of, rate, hours):
    book = PriceBook.load(conn, start, end, as_of, [area])
    values = []
    for hour in hours:
        quote = book.hour(area, hour, as_of)
        values.append({"eur_mwh": quote.eur, "dkk_kwh": (quote.dkk if quote.dkk is not None else quote.eur * rate) / 1000,
                       "status": "official"} if quote else None)
    return {"kind": "official", "values": values}


def compare_forecasts(conn, area, day, mode, model, as_of, rate):
    start, end = local_midnight(day), local_midnight(day + (DAY if mode == "delivery" else 8 * DAY))
    hours = list(hours_between(start, end))
    horizons = range(1, 8) if mode == "delivery" else (0,)
    selected = [(lead, select_run(conn, area, day - lead * DAY, start, end, as_of, model)) for lead in horizons]
    forecast_ids = [run["id"] for _, run in selected if run is not None]
    price_by_run = {}
    if forecast_ids:
        query = select(points.c.forecast_id, points.c.start, points.c.eur_mwh, points.c.dkk_kwh, points.c.status).where(
            points.c.forecast_id.in_(forecast_ids), points.c.start >= start, points.c.start < end,
        )
        for row in conn.execute(query).mappings():
            price_by_run.setdefault(row["forecast_id"], {})[utc(row["start"], assume_utc=True)] = {
                "eur_mwh": row["eur_mwh"], "dkk_kwh": row["dkk_kwh"], "status": row["status"],
            }
    series = [official_series(conn, area, start, end, as_of, rate, hours)]
    for lead, run in selected:
        metadata = {"forecast_id": run["id"], "issued_at": run["created_at"], "model_id": run["model_id"],
                    "model_version": run["model_version"]} if run is not None else {}
        archived = price_by_run.get(metadata.get("forecast_id"), {})
        series.append({"kind": "archive", "calendar_days_before": lead if mode == "delivery" else None,
                       **metadata, "values": [archived.get(hour) for hour in hours]})
    return {"area": area, "date": day, "mode": mode, "intervals": [
        {"start": hour, "end": hour + HOUR, "local_day": hour.astimezone(COPENHAGEN).date()} for hour in hours
    ], "series": series}
