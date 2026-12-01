import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from sqlalchemy import func, select

from .db import lock, jsonable, set_state
from .evaluate import score_pending
from .forecast import generate
from .features import PriceBook
from .germany import GERMANY_MODEL
from .intelligence import analyze_market, collect_feed
from .restload import register_model as register_restload_model
from .restload_sources import dk1_components, gas_signals, german_components
from .schema import jobs, models, runs, state
from .sources import (HTTP, backfill_weather, entsoe_load, gas_storage, german_grid_load, german_industry,
                      grid_forecasts, grid_settlement, import_prices, licensed_indicators, persist_signals,
                      reservoirs, weather)
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc, utcnow
from .training import train
from .weather_curve_study import replay as replay_weather_curve

log = logging.getLogger(__name__)


def attempt(engine, name, fn, *, lock_name=None):
    with lock(engine, lock_name or f"job:{name}") as acquired:
        if not acquired:
            return {"state": "locked"}
        started = utcnow()
        with engine.begin() as conn:
            ident = conn.scalar(jobs.insert().values(job=name, started_at=started, state="running")
                                .returning(jobs.c.id))
        try:
            result = fn()
            detail = jsonable(result if isinstance(result, dict) else {"result": result})
            status = result.get("state", "ok") if isinstance(result, dict) else "ok"
            log.info("%s %s", name, status)
        except Exception as error:
            from .sources import SourceError
            status = "error"
            detail = {"error_type": type(error).__name__}
            if isinstance(error, SourceError):
                detail["message"] = str(error)
            else:
                stack = []
                traceback = error.__traceback__
                while traceback:
                    frame = traceback.tb_frame
                    stack.append(f"{frame.f_code.co_name}:{traceback.tb_lineno}")
                    traceback = traceback.tb_next
                detail["trace"] = stack[-8:]
            log.error("%s failed: %s", name, detail)
        with engine.begin() as conn:
            conn.execute(jobs.update().where(jobs.c.id == ident).values(
                finished_at=utcnow(), state=status, detail=detail
            ))
        return {"state": status, **(detail or {})}


def source_job(engine, name, fn):
    def act():
        with HTTP() as http:
            rows = fn(http)
        result = persist_signals(engine, rows)
        return {"state": "ok" if result["rows_read"] > result["missing"] else "missing", **result}
    return attempt(engine, name, act)


def last_attempt(conn, name):
    return conn.execute(select(jobs).where(jobs.c.job == name).order_by(jobs.c.id.desc())
                        .limit(1)).mappings().first()


def recent_prices(engine, cfg):
    now = utcnow()
    start, end = floor_hour(now) - 7 * DAY, floor_hour(now) + 3 * DAY
    with HTTP() as http:
        results = import_prices(engine, http, cfg, start, end)
    seen = sum(r["areas"].get("DK1", 0) for r in results.values())
    return {"state": "ok" if seen else "missing", "datasets": results}


def backfill(engine, cfg, start, end):
    if start >= end:
        raise ValueError("Start must precede end")
    # The provider rate-limits per dataset. One bounded bulk request per feed
    # avoids offset polling and preserves the history in one pass.
    if end - start > 1828 * DAY:
        raise ValueError("Use at most five years per backfill invocation")
    with HTTP() as http:
        datasets = import_prices(engine, http, cfg, start, end, backfill=True)
    return {"state": "ok" if any(d["read"] for d in datasets.values()) else "missing",
            "datasets": datasets}


def initialize_prices(engine, cfg):
    # Initial history is fetched in one window per dataset to reduce provider rate pressure.
    with engine.connect() as conn:
        marker = conn.scalar(select(state.c.value).where(state.c.key == "bootstrap_prices"))
    if marker and marker["days"] == cfg.bootstrap_days:
        return {"state": "complete"}
    now = floor_hour(utcnow())
    with HTTP() as http:
        info = import_prices(engine, http, cfg, now - cfg.bootstrap_days * DAY,
                             now + 3 * DAY, backfill=True)
    if not sum(x["areas"].get("DK1", 0) for x in info.values()):
        return {"state": "missing", "datasets": info}
    with engine.begin() as conn:
        set_state(conn, "bootstrap_prices", {"days": cfg.bootstrap_days, "completed_at": utcnow()})
    return {"state": "ok", "datasets": info}


def poll_prices(engine, cfg):
    now = utcnow()
    with engine.connect() as conn:
        last = last_attempt(conn, "bootstrap")
        marker = conn.scalar(select(state.c.value).where(state.c.key == "bootstrap_prices"))
    if not marker or marker["days"] != cfg.bootstrap_days:
        result = attempt(engine, "bootstrap", lambda: initialize_prices(engine, cfg), lock_name="prices")
        if result["state"] in ("ok", "locked") or (
            result["state"] == "error" and "429" in result.get("message", "")
        ):
            return result
    # The bootstrap request just refreshed the live window as well.
    if last and last["state"] == "ok" and utc(last["finished_at"], assume_utc=True) > now - 10 * HOUR / 60:
        return {"state": "recent_bootstrap"}
    # Query normally at the release window and when quotes are late. Limit full refreshes when coverage is complete.
    tomorrow = now.astimezone(COPENHAGEN).date() + DAY
    a, b = local_midnight(tomorrow), local_midnight(tomorrow + DAY)
    local = now.astimezone(COPENHAGEN)
    check_start, check_end = (a, b) if local.hour >= 13 else (local_midnight(tomorrow - DAY), a)
    with engine.connect() as conn:
        book = PriceBook.load(conn, check_start, check_end, now, ["DK1"])
        refresh = conn.scalar(select(func.max(jobs.c.finished_at)).where(
            jobs.c.job.in_(("bootstrap", "energinet-prices")), jobs.c.state == "ok"
        ))
    if refresh and utc(refresh, assume_utc=True) > now - 4 * HOUR and all(
        book.hour("DK1", t, now) for t in hours_between(check_start, check_end)
    ):
        return {"state": "official_coverage_complete"}
    return attempt(engine, "energinet-prices", lambda: recent_prices(engine, cfg), lock_name="prices")


def market_feeds(engine, cfg):
    for url in dict.fromkeys(x.strip() for x in cfg.news_feeds.split(",") if x.strip()):
        from urllib.parse import urlsplit
        host = urlsplit(url).hostname or "invalid"
        from .db import digest
        with HTTP() as http:
            attempt(engine, f"rss:{host[:54]}:{digest(url)[:8]}", lambda: collect_feed(engine, http, url))
    return attempt(engine, "openai-intelligence", lambda: analyze_market(engine, cfg))


def weather_job(engine, cfg):
    if not cfg.weather_enabled:
        return attempt(engine, "open-meteo", lambda: {"state": "disabled"})
    return source_job(engine, "open-meteo", lambda http: weather(http, cfg))


def archive_weather_job(engine, cfg):
    if not cfg.weather_enabled or not cfg.weather_archive_days:
        return attempt(engine, "open-meteo-archive", lambda: {"state": "disabled"})
    end = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - cfg.weather_archive_days * DAY
    # Keep the same UTC day parity between runs so the import resumes without re-fetching.
    if cfg.weather_archive_days >= 2:
        start += (start.toordinal() % 2) * DAY
    result = attempt(engine, "open-meteo-archive", lambda: backfill_weather(engine, cfg, start, end, 2))
    if cfg.auto_train and result.get("runs_imported", 0):
        with engine.connect() as conn:
            existing = conn.scalar(select(models.c.version).where(models.c.model_id == GERMANY_MODEL).limit(1))
        if not existing:
            trained = attempt(engine, "training", lambda: train(engine, cfg))
            if trained.get("germany_weather", {}).get("state") == "ok":
                forecast_job(engine, cfg)
    return result


def german_load_jobs(engine, cfg):
    if not cfg.smard_enabled:
        return attempt(engine, "smard-de-load", lambda: {"state": "disabled"})
    now = floor_hour(utcnow())
    source_job(engine, "smard-de-load", lambda http: german_grid_load(http, now - 3 * DAY, now, forecast=False))
    return source_job(engine, "smard-de-load-forecast",
                      lambda http: german_grid_load(http, now - DAY, now + 3 * DAY, forecast=True))


def grid_job(engine, cfg):
    now = floor_hour(utcnow())
    return source_job(engine, "energinet-grid-forecast",
                      lambda http: grid_forecasts(http, cfg, now - DAY, now + 3 * DAY))


def ancillary_jobs(engine, cfg):
    now = floor_hour(utcnow())
    source_job(engine, "energinet-settlement",
               lambda http: grid_settlement(http, cfg, now - 45 * DAY, now))
    source_job(engine, "nve-reservoirs", reservoirs)
    source_job(engine, "eurostat-de-industry", german_industry)
    if cfg.entsoe_token.get_secret_value():
        source_job(engine, "entsoe-load", lambda http: entsoe_load(http, cfg, now - 3 * DAY, now + 3 * DAY))
        if not cfg.smard_enabled:
            source_job(engine, "entsoe-de-load",
                       lambda http: entsoe_load(http, cfg, now - 3 * DAY, now + 3 * DAY, area="DE"))
    else:
        attempt(engine, "entsoe-load", lambda: {"state": "disabled", "reason": "ENTSOE_TOKEN missing"})
    if cfg.gie_api_key.get_secret_value():
        source_job(engine, "gie-gas-storage", lambda http: gas_storage(http, cfg))
    else:
        attempt(engine, "gie-gas-storage", lambda: {"state": "disabled", "reason": "GIE_API_KEY missing"})
    if cfg.licensed_market_csv:
        attempt(engine, "licensed-market", lambda: persist_signals(engine, licensed_indicators(cfg.licensed_market_csv)))
    else:
        attempt(engine, "licensed-market", lambda: {"state": "disabled", "reason": "LICENSED_MARKET_CSV missing"})


def forecast_job(engine, cfg):
    return attempt(engine, "forecast", lambda: generate(engine, cfg))


def weekly_weather_curve_study(engine, cfg):
    def run():
        now = utcnow()
        # Allow eight days for the final issuance's unknown delivery week to settle.
        holdout_start = now.astimezone(COPENHAGEN).date() - 15 * DAY
        with engine.connect() as conn:
            report = replay_weather_curve(conn, holdout_start, 42, 7, now, cfg.eur_dkk, cfg.model_threads)
        scored = report["state"] == "scored"
        message = ("Sammenligningen er klar under Prognosepræcision." if scored else
                   "Afventer mindst 14 brugbare træningsdatoer og 7 senere testdatoer.")
        return {"state": "ok" if scored else "insufficient_data", "message": message, "report": report}

    return attempt(engine, "weather-curve-study", run)


def restload_jobs(engine, cfg):
    attempt(engine, "restload-model", lambda: register_restload_model(engine, cfg))
    source_job(engine, "restload-the", lambda http: gas_signals(http, cfg))
    source_job(engine, "restload-de", german_components)
    source_job(engine, "restload-dk1", lambda http: dk1_components(http, cfg))


def cycle(engine, cfg, *, startup=False):
    with lock(engine, "cycle") as held:
        if not held:
            return {"state": "locked"}
        poll_prices(engine, cfg)
        if startup:
            weather_job(engine, cfg)
            grid_job(engine, cfg)
        forecast = forecast_job(engine, cfg)
        attempt(engine, "evaluation", lambda: score_pending(engine))
        if startup:
            if cfg.restload_enabled:
                restload_jobs(engine, cfg)
                forecast = forecast_job(engine, cfg)
            with engine.connect() as conn:
                recent_training = last_attempt(conn, "training")
            if cfg.auto_train and (not recent_training or recent_training["state"] != "ok"):
                result = attempt(engine, "training", lambda: train(engine, cfg))
                if result["state"] == "ok":
                    forecast = forecast_job(engine, cfg)
        return forecast


def worker_health(engine, *, max_age=8 * HOUR):
    with engine.connect() as conn:
        heartbeat = conn.scalar(select(state.c.value).where(state.c.key == "worker_heartbeat"))
    return heartbeat is not None and utc(heartbeat["now"]) >= utcnow() - max_age


def serve_worker(engine, cfg):
    scheduler = BlockingScheduler(timezone=COPENHAGEN, job_defaults={"coalesce": True, "max_instances": 1,
                                                                     "misfire_grace_time": 3600})
    now = utcnow()

    def heartbeat():
        with engine.begin() as conn:
            set_state(conn, "worker_heartbeat", {"now": utcnow()})

    scheduler.add_job(heartbeat, "interval", minutes=1, id="heartbeat", next_run_time=now)
    scheduler.add_job(lambda: cycle(engine, cfg, startup=True), id="startup", next_run_time=now)
    scheduler.add_job(lambda: cycle(engine, cfg), "interval", minutes=cfg.price_poll_minutes, id="prices_forecast")
    scheduler.add_job(lambda: weather_job(engine, cfg), "interval", hours=3, id="weather")
    scheduler.add_job(lambda: archive_weather_job(engine, cfg), "interval", days=1, id="weather_archive",
                      next_run_time=now + 2 * HOUR / 60)
    scheduler.add_job(lambda: german_load_jobs(engine, cfg), "interval", hours=3, id="german_load",
                      next_run_time=now + HOUR / 60)
    scheduler.add_job(lambda: grid_job(engine, cfg), "interval", hours=2, id="grid")
    if cfg.restload_enabled:
        scheduler.add_job(lambda: restload_jobs(engine, cfg), "interval", hours=6, id="restload_inputs")
    scheduler.add_job(lambda: ancillary_jobs(engine, cfg), "cron", hour=10, minute=10, id="ancillary",
                      next_run_time=now + 10 * HOUR / 60)
    scheduler.add_job(lambda: market_feeds(engine, cfg), "interval", hours=1, id="intelligence",
                      next_run_time=now + 5 * HOUR / 60)
    if cfg.auto_train:
        scheduler.add_job(lambda: attempt(engine, "training", lambda: train(engine, cfg)), "cron",
                          day_of_week="sun", hour=3, minute=20, id="training")
        scheduler.add_job(lambda: weekly_weather_curve_study(engine, cfg), "cron",
                          day_of_week="mon", hour=4, minute=15, id="weather_curve_study")
    log.info("Scheduler started with %s jobs", len(scheduler.get_jobs()))
    scheduler.start()
