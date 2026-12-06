from datetime import date, datetime
import secrets
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy.exc import SQLAlchemyError

from .api_models import (
    AccuracyResponse, BatteryResponse, EventsResponse, ForecastComparisonResponse, ForecastCurvesResponse,
    HealthResponse, HistoryResponse, IndicatorsResponse, IntelligenceResponse, ModelsResponse,
)
from .battery import battery_report
from .spike_archive import ArchiveDay, history as spike_history
from .p90_dashboard import Dashboard as P90Dashboard, fetch_dashboard
from .config import settings
from .db import engine_for, jsonable
from .evaluate import LEAD_DAYS, accuracy
from .features import PriceBook
from .forecast_comparison import compare_forecasts
from .schema import analyses, articles, champion, events, jobs, models, points, runs, scores, signals, state
from .timebase import DAY, HOUR, floor_hour, utc, utcnow

STATIC = Path(__file__).with_name("static")
UTCDate = Annotated[datetime, Query(description="ISO 8601, UTC offset required")]


class ActualPrice(BaseModel):
    id: int
    area: str
    start: datetime
    end: datetime
    resolution_minutes: int
    eur_mwh: float | None
    dkk_kwh: float | None
    source: str
    published_at: datetime | None
    retrieved_at: datetime
    availability_basis: str
    quality: str
    currency_basis: Literal["provider_dkk", "configured_eur_dkk"] | None
    source_version: str | None


class ActualResponse(BaseModel):
    area: str
    start: datetime
    end: datetime
    rows: list[ActualPrice]


class ForecastPoint(BaseModel):
    start: datetime
    end: datetime
    lead_hours: float
    hours_after_official: int
    horizon: Literal["official", "short", "medium", "long"]
    status: Literal["official", "predicted", "missing"]
    official_at_issue: bool
    eur_mwh: float | None
    dkk_kwh: float | None
    p10: float | None
    p50: float | None
    p90: float | None
    p10_dkk_kwh: float | None
    p50_dkk_kwh: float | None
    p90_dkk_kwh: float | None
    weekly_level: str | None
    seasonal_level: str | None
    quality: dict[str, Any]
    input_ids: dict[str, Any]


class ForecastResponse(BaseModel):
    id: str
    cycle_id: str
    area: str
    model_id: str
    model_version: str
    created_at: datetime
    anchor: datetime
    start: datetime
    end: datetime
    resolution_minutes: int
    is_champion: bool
    inputs: dict[str, Any]
    summary: dict[str, Any]
    points: list[ForecastPoint]


def authorized(request: Request):
    cfg = request.app.state.settings
    if cfg.allow_unauthenticated:
        return
    method, _, supplied = request.headers.get("Authorization", "").partition(" ")
    username = cfg.dashboard_user
    if method.lower() == "basic":
        import base64
        try:
            user, separator, password = base64.b64decode(supplied, validate=True).decode("utf-8").partition(":")
        except (UnicodeError, ValueError):
            user, separator, password = "", "", ""
        expected_password = cfg.dashboard_password.get_secret_value()
        if separator and secrets.compare_digest(user.encode(), username.encode()) and secrets.compare_digest(
            password.encode(), expected_password.encode()
        ):
            return
    elif method.lower() == "bearer" and request.url.path.startswith("/api/v1/"):
        token = cfg.ems_api_token.get_secret_value()
        if token and secrets.compare_digest(supplied.encode(), token.encode()):
            return
    raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": 'Basic realm="EMS", charset="UTF-8"'})


def ensure_utc(value):
    try:
        return utc(value)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


def point_payload(row, fx):
    after = row["hours_after_official"]
    horizon = "official" if row["status"] == "official" else "short" if after < 48 else "medium" if after < 96 else "long"
    payload = dict(row)
    payload.update(horizon=horizon, official_at_issue=row["status"] == "official")
    for name in ("p10", "p50", "p90"):
        payload[f"{name}_dkk_kwh"] = row[name] * fx / 1000 if row[name] is not None else None
    return payload


def create_app(config=None, engine=None):
    cfg = config or settings()
    db = engine or engine_for(cfg)
    app = FastAPI(title="EMS Price Predictor & Market Intelligence", version="1.0.0",
                  description="DK1 day-ahead prices and archived forecasts. Intervals are UTC, [start, end). "
                              "Prices exclude tariffs, taxes and VAT. Use Basic auth or an EMS Bearer token.",
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = cfg
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    auth = [Depends(authorized)]

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        try:
            with db.connect() as conn:
                conn.execute(text("SELECT 1 FROM forecast_run LIMIT 1"))
        except SQLAlchemyError:
            raise HTTPException(503, "Database or migrations unavailable") from None
        return {"status": "ok"}

    @app.get("/", dependencies=auth, include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC.parent / "dashboard.html", headers={
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        })

    @app.get("/openapi.json", dependencies=auth, include_in_schema=False)
    def openapi():
        schema = app.openapi()
        schema["components"]["securitySchemes"] = {
            "BasicAuth": {"type": "http", "scheme": "basic"},
            "EMSToken": {"type": "http", "scheme": "bearer"},
        }
        schema["security"] = [{"BasicAuth": []}, {"EMSToken": []}]
        return schema

    @app.get("/docs", dependencies=auth, include_in_schema=False)
    def api_docs():
        from fastapi.openapi.docs import get_swagger_ui_html
        return get_swagger_ui_html(openapi_url="/openapi.json", title="EMS REST API")

    @app.get("/api/v1/prices/actual", dependencies=auth, response_model=ActualResponse)
    def actual(area: str = "DK1", start: UTCDate | None = None, end: UTCDate | None = None,
               as_of: UTCDate | None = None):
        cutoff = ensure_utc(as_of) if as_of else utcnow()
        start = ensure_utc(start) if start else floor_hour(cutoff) - DAY
        end = ensure_utc(end) if end else floor_hour(cutoff) + 3 * DAY
        if area not in cfg.area_list:
            raise HTTPException(422, "Unknown configured area")
        if not start < end <= start + 32 * DAY:
            raise HTTPException(422, "Choose an ordered time range of at most 32 days")
        with db.connect() as conn:
            book = PriceBook.load(conn, start, end, cutoff, [area])
        result = []
        for _, time in sorted(book.by_time):
            row = book.native(area, time, cutoff)
            if not row:
                continue
            dkk = row["dkk_mwh"]
            factor = "provider_dkk" if dkk is not None else "configured_eur_dkk" if row["eur_mwh"] is not None else None
            if factor == "configured_eur_dkk":
                dkk = row["eur_mwh"] * cfg.eur_dkk
            result.append({**row, "dkk_kwh": dkk / 1000 if dkk is not None else None, "currency_basis": factor})
        return jsonable({"area": area, "start": start, "end": end, "rows": result})

    @app.get("/api/v1/forecast", dependencies=auth, response_model=ForecastResponse)
    def forecast(area: Literal["DK1"] = "DK1", hours: Annotated[int, Query(ge=1, le=168)] = 168,
                 model: str | None = None, forecast_id: str | None = None):
        query = select(runs, models.c.model_id).join(models, models.c.version == runs.c.model_version).where(runs.c.area == area)
        if forecast_id:
            query = query.where(runs.c.id == forecast_id)
        elif model:
            query = query.where((runs.c.model_version == model) | (models.c.model_id == model))
        else:
            query = query.where(runs.c.is_champion)
        with db.connect() as conn:
            run = conn.execute(query.order_by(runs.c.created_at.desc()).limit(1)).mappings().first()
            if not run:
                raise HTTPException(404, "Forecast unavailable")
            end = min(utc(run["end"], assume_utc=True), utc(run["anchor"], assume_utc=True) + hours * HOUR)
            rows = conn.execute(select(points).where(points.c.forecast_id == run["id"], points.c.start < end)
                                .order_by(points.c.start)).mappings()
            return jsonable({**run, "end": end, "points": [point_payload(row, run["inputs"]["eur_dkk"]) for row in rows]})

    @app.get("/api/v1/forecast/series", dependencies=auth, response_model=ForecastCurvesResponse)
    def forecast_series(forecast_id: Annotated[str, Query(min_length=1, max_length=36)]):
        """Return one price curve per model from the reference forecast's cycle for its first 168 hours."""
        with db.connect() as conn:
            reference = conn.execute(select(runs).where(runs.c.id == forecast_id)).mappings().first()
            if reference is None:
                raise HTTPException(404, "Forecast unavailable")
            candidates = conn.execute(select(
                runs.c.id, runs.c.model_version, models.c.model_id,
            ).join(models, models.c.version == runs.c.model_version).where(
                runs.c.area == reference["area"], runs.c.created_at == reference["created_at"],
                runs.c.cycle_id == reference["cycle_id"],
            ).order_by(runs.c.is_champion.desc(), models.c.created_at.desc(), runs.c.model_version.desc())).mappings()
            by_model = {}
            for row in candidates:
                by_model.setdefault(row["model_id"], dict(forecast_id=row["id"], model_id=row["model_id"],
                                                          model_version=row["model_version"], points=[]))
            curves = {row["forecast_id"]: row for row in by_model.values()}
            end = utc(reference["start"], assume_utc=True) + 168 * HOUR
            query = select(points.c.forecast_id, points.c.start, points.c.eur_mwh).where(
                points.c.forecast_id.in_(curves), points.c.status == "predicted", points.c.eur_mwh.is_not(None),
                points.c.start >= reference["start"], points.c.start < end,
            ).order_by(points.c.start)
            for row in conn.execute(query).mappings():
                curves[row["forecast_id"]]["points"].append(dict(start=row["start"], eur_mwh=row["eur_mwh"]))
        return jsonable({"cycle_id": reference["cycle_id"], "series": list(by_model.values())})

    @app.get("/api/v1/forecast/comparison", dependencies=auth, response_model=ForecastComparisonResponse)
    def forecast_comparison(day: Annotated[date, Query(alias="date", description="Date in Europe/Copenhagen")],
                            mode: Literal["delivery", "issue"] = "delivery", area: Literal["DK1"] = "DK1",
                            model: str | None = None):
        """Overlay official DK1 prices and the latest archived run per local issue day."""
        try:
            with db.connect() as conn:
                return jsonable(compare_forecasts(conn, area, day, mode, model, utcnow(), cfg.eur_dkk))
        except OverflowError as error:
            raise HTTPException(422, "Comparison range exceeds the supported date range") from error

    @app.get("/api/v1/forecast/history", dependencies=auth, response_model=HistoryResponse,
             response_model_exclude_unset=True)
    def forecast_history(area: Literal["DK1"] = "DK1", model: str | None = None,
                         target: UTCDate | None = None, limit: Annotated[int, Query(ge=1, le=1000)] = 100):
        query = select(runs.c.id, runs.c.cycle_id, runs.c.model_version, models.c.model_id, runs.c.created_at,
                       runs.c.anchor, runs.c.start, runs.c.end, runs.c.is_champion).join(
            models, models.c.version == runs.c.model_version).where(runs.c.area == area)
        if model:
            query = query.where((runs.c.model_version == model) | (models.c.model_id == model))
        if target:
            target = floor_hour(ensure_utc(target))
            query = query.join(points, points.c.forecast_id == runs.c.id).outerjoin(
                scores, and_(points.c.forecast_id == scores.c.forecast_id, points.c.start == scores.c.start)
            ).where(points.c.start == target).add_columns(
                points.c.eur_mwh, points.c.p10, points.c.p50, points.c.p90, points.c.status,
                points.c.lead_hours, scores.c.actual_eur_mwh, scores.c.error)
        with db.connect() as conn:
            rows = conn.execute(query.order_by(runs.c.created_at.desc()).limit(limit)).mappings().all()
            comparisons = {}
            if target:
                near = or_(*(points.c.lead_hours.between(day * 24 - 3, day * 24 + 3) for day in LEAD_DAYS))
                reference_rows = conn.execute(query.where(near, points.c.status == "predicted")
                                             .order_by(runs.c.created_at.desc())).mappings()
                for row in reference_rows:
                    day = min(LEAD_DAYS, key=lambda d: abs(d * 24 - row["lead_hours"]))
                    key = day, row["model_version"]
                    distance = abs(row["lead_hours"] - day * 24)
                    if key not in comparisons or distance < comparisons[key][0]:
                        comparisons[key] = (distance, {"lead_day": day, **row})
        return jsonable({"area": area, "target": target, "rows": [dict(row) for row in rows],
                         "lead_comparisons": [comparisons[key][1] for key in sorted(comparisons)]})

    @app.get("/api/v1/forecast/accuracy", dependencies=auth, response_model=AccuracyResponse)
    def forecast_accuracy(days: Annotated[int, Query(ge=1, le=90)] = 30, model: str | None = None,
                          lead_day: Annotated[int | None, Query(description="1, 2, 3, 5 or 7 days")] = None):
        if lead_day is not None and lead_day not in (1, 2, 3, 5, 7):
            raise HTTPException(422, "lead_day must be 1, 2, 3, 5 or 7")
        with db.connect() as conn:
            return accuracy(conn, days, model, lead_day)

    @app.get("/api/v1/forecast/battery", dependencies=auth, response_model=BatteryResponse)
    def forecast_battery(days: Annotated[int, Query(ge=1, le=30)] = 7,
                         lead_day: Annotated[int | None, Query(description="24-hour periods before Copenhagen delivery midnight, ±3 hours")] = None):
        """Compare simulated plans from one common, entirely predicted issue cycle per DK1 delivery day.

        Spreads and whole-day MAE use EUR/MWh. The ranking uses matched days only, averaging across days.
        Discharge follows charge within the same local day. The simulation assumes lossless spot arbitrage.
        """
        if lead_day is not None and lead_day not in LEAD_DAYS:
            raise HTTPException(422, "lead_day must be 1, 2, 3, 5 or 7")
        with db.connect() as conn:
            return jsonable({**battery_report(conn, days, now=utcnow(), lead_day=lead_day), "eur_dkk": cfg.eur_dkk})

    @app.get("/api/v1/p90-comparison", dependencies=auth, response_model=P90Dashboard)
    def p90_comparison():
        """DK1 D-2 upper bounds in øre/kWh for the latest 30 deliveries and totals for all scored deliveries."""
        return fetch_dashboard(cfg.spike_feed_url)

    @app.get("/api/v1/spike-warnings", dependencies=auth, response_model=list[ArchiveDay])
    def spike_warnings(limit: Annotated[int, Query(ge=1, le=365)] = 60):
        """DK1 D−2 live decisions, two-hour sale windows and subsequent official outcomes in øre/kWh."""
        with db.connect() as conn:
            return spike_history(conn, limit)

    @app.get("/api/v1/market/intelligence", dependencies=auth, response_model=IntelligenceResponse)
    def intelligence(limit: Annotated[int, Query(ge=1, le=90)] = 15):
        with db.connect() as conn:
            rows = conn.execute(select(analyses).order_by(analyses.c.created_at.desc()).limit(limit)).mappings()
            return jsonable({"enabled": bool(cfg.openai_api_key.get_secret_value()), "rows": [dict(row) for row in rows]})

    @app.get("/api/v1/market/events", dependencies=auth, response_model=EventsResponse)
    def market_events(limit: Annotated[int, Query(ge=1, le=150)] = 35):
        with db.connect() as conn:
            rows = conn.execute(select(events, articles.c.url, articles.c.source, articles.c.title,
                                       articles.c.published_at, articles.c.retrieved_at).join(
                articles, articles.c.id == events.c.article_id
            ).order_by(events.c.created_at.desc()).limit(limit)).mappings().all()
            news = conn.execute(select(articles).order_by(articles.c.retrieved_at.desc(), articles.c.id.desc())
                                .limit(limit)).mappings().all()
            return jsonable({"rows": [dict(row) for row in rows], "news": [dict(row) for row in news]})

    @app.get("/api/v1/market/indicators", dependencies=auth, response_model=IndicatorsResponse)
    def indicators():
        with db.connect() as conn:
            now = utcnow()
            ranked = select(signals.c.id, func.row_number().over(
                partition_by=(signals.c.name, signals.c.area),
                order_by=(signals.c.start.desc(), signals.c.available_at.desc(), signals.c.id.desc()),
            ).label("position")).where(signals.c.kind == "indicator",
                                       signals.c.start <= now, signals.c.available_at <= now).subquery()
            rows = conn.execute(select(signals).join(ranked, ranked.c.id == signals.c.id)
                                .where(ranked.c.position == 1).order_by(signals.c.name, signals.c.area)).mappings()
            return jsonable({"rows": [dict(row) for row in rows]})

    @app.get("/api/v1/models", dependencies=auth, response_model=ModelsResponse)
    def model_versions(limit: Annotated[int, Query(ge=1, le=150)] = 40):
        with db.connect() as conn:
            rows = conn.execute(select(models).order_by(models.c.created_at.desc()).limit(limit)).mappings().all()
            selected = conn.scalar(select(champion.c.version).where(champion.c.area == "DK1"))
            return jsonable({"champion": selected, "rows": [dict(row) for row in rows]})

    @app.get("/api/v1/health", dependencies=auth, response_model=HealthResponse)
    def status():
        healthz()
        with db.connect() as conn:
            latest_job = select(func.max(jobs.c.id)).group_by(jobs.c.job)
            last_success = {
                row.job: row.finished_at for row in conn.execute(select(
                    jobs.c.job, func.max(jobs.c.finished_at).label("finished_at")
                ).where(jobs.c.state == "ok").group_by(jobs.c.job))
            }
            latest = conn.execute(select(jobs).where(jobs.c.id.in_(latest_job)).order_by(jobs.c.job)).mappings().all()
            heartbeat = conn.scalar(select(state.c.value).where(state.c.key == "worker_heartbeat"))
            last_forecast = conn.execute(select(runs.c.id, runs.c.created_at, runs.c.anchor).where(
                runs.c.is_champion).order_by(runs.c.created_at.desc()).limit(1)).mappings().first()
        fresh = bool(heartbeat and utc(heartbeat["now"]) > utcnow() - 5 * HOUR / 60)
        return jsonable({"database": "ok", "worker": "online" if fresh else "offline",
                         "heartbeat": heartbeat, "jobs": [{**item, "last_success": last_success.get(item["job"])}
                                                          for item in latest],
                         "latest_forecast": dict(last_forecast) if last_forecast else None})

    return app
