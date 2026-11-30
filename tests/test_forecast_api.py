from datetime import date, timedelta

from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select

from ems.api import create_app
from ems.baselines import RECENT_BASELINE
from ems.evaluate import aggregate, score_pending
from ems.forecast import generate
from ems.schema import models, points, runs, scores
from ems.sources import store_prices
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc, utcnow
from test_market import price


def hourly_prices(start, end, eur, fetched, dkk=725):
    records = []
    for hour in hours_between(start, end):
        records.extend(price(hour + timedelta(minutes=15 * i), eur, dkk, retrieved=fetched) for i in range(4))
    return records


def test_empty_start_produces_missing_not_synthetic(db, cfg):
    origin = utc("2026-11-20T22:13Z")
    result = generate(db, cfg, origin=origin)
    assert result["missing_hours"] == 168
    client = TestClient(create_app(cfg, db))
    run = client.get("/api/v1/forecast").json()
    assert len(run["points"]) == 168
    assert all(p["status"] == "missing" and p["eur_mwh"] is None for p in run["points"])
    assert client.get("/api/v1/forecast/accuracy", params={"lead_day": 7}).status_code == 200
    assert client.get("/api/v1/forecast/accuracy", params={"lead_day": 4}).status_code == 422
    assert client.get("/api/v1/prices/actual", params={"start": "2026-11-20T00:00"}).status_code == 422


def test_forecasts_are_archived_matched_and_versioned(db, cfg):
    start = floor_hour(utcnow()) - 10 * DAY
    origin = start + timedelta(minutes=10)
    with db.begin() as conn:
        store_prices(conn, hourly_prices(start - 20 * DAY, start - DAY, 55, start - DAY))
        store_prices(conn, hourly_prices(start, start + HOUR, 38, start - HOUR))
        store_prices(conn, [price(start + HOUR, 40, retrieved=start - HOUR)])
    first = generate(db, cfg, origin=origin)
    second = generate(db, cfg, origin=origin + timedelta(minutes=3))
    assert first["forecast_ids"] != second["forecast_ids"]
    target = start + 2 * HOUR
    with db.begin() as conn:
        store_prices(conn, hourly_prices(target, target + HOUR, 90, start + HOUR))
    assert score_pending(db)["matched"] == 2
    assert score_pending(db)["matched"] == 0
    with db.connect() as conn:
        assert conn.scalar(select(func.count()).select_from(runs)) == 2
        assert conn.scalar(select(func.count()).select_from(points)) == 340
        assert conn.scalar(select(func.count()).select_from(scores)) == 2
    client = TestClient(create_app(cfg, db))
    actual = client.get("/api/v1/prices/actual", params={
        "start": start.isoformat(), "end": (start + HOUR).isoformat(), "as_of": origin.isoformat()
    }).json()["rows"]
    assert len(actual) == 4 and actual[0]["dkk_kwh"] == .725
    run = client.get("/api/v1/forecast", params={"forecast_id": first["forecast_ids"][0], "hours": 1}).json()
    assert len(run["points"]) == 3
    assert run["points"][0]["official_at_issue"]
    assert run["points"][0]["dkk_kwh"] == .725
    assert run["points"][1]["quality"]["official_feed_gap"]
    assert run["points"][1]["input_ids"]["partial_official_prices"]
    assert run["points"][2]["dkk_kwh"] == 55 * cfg.eur_dkk / 1000
    history = client.get("/api/v1/forecast/history", params={"target": target.isoformat()}).json()["rows"]
    assert len(history) == 2
    assert all(row["actual_eur_mwh"] == 90 and row["error"] == -35 for row in history)
    accuracy = client.get("/api/v1/forecast/accuracy").json()
    assert accuracy["by_version"][0]["mae"] == 35


def test_auth_and_openapi(db, cfg):
    private = cfg.model_copy(update={
        "allow_unauthenticated": False, "dashboard_password": SecretStr("a long test password"),
        "ems_api_token": SecretStr("a-test-token-with-more-than-24-characters"),
    })
    client = TestClient(create_app(private, db))
    assert client.get("/healthz").status_code == 200
    assert client.get("/").status_code == 401
    assert client.get("/static/index.html").status_code == 404
    assert client.get("/api/v1/health").status_code == 401
    assert client.get("/api/v1/forecast/comparison", params={"date": "2026-11-22"}).status_code == 401
    auth = private.dashboard_user, private.dashboard_password.get_secret_value()
    assert client.get("/", auth=auth).status_code == 200
    spec = client.get("/openapi.json", auth=auth).json()
    assert "ForecastResponse" in spec["components"]["schemas"]
    assert "ForecastComparisonResponse" in spec["components"]["schemas"]
    bearer = {"Authorization": "Bearer " + private.ems_api_token.get_secret_value()}
    assert client.get("/api/v1/health", headers=bearer).status_code == 200


def test_comparison_overlays_published_prices_and_local_issue_days(db, cfg, monkeypatch):
    delivery = date(2026, 10, 25)
    start, end = local_midnight(delivery), local_midnight(delivery + DAY)
    monkeypatch.setattr("ems.api.utcnow", lambda: end + DAY)
    with db.begin() as conn:
        store_prices(conn, hourly_prices(start - 36 * DAY, start - 9 * DAY, 55, start - 8 * DAY))
        store_prices(conn, hourly_prices(start, end, 90, start - 10 * HOUR, dkk=675))

    issued_four_days_before = local_midnight(delivery - 4 * DAY) + 14 * HOUR
    generate(db, cfg, origin=issued_four_days_before - HOUR)
    latest = generate(db, cfg, origin=issued_four_days_before)["forecast_ids"][0]
    sixth = generate(db, cfg, origin=local_midnight(delivery - 6 * DAY) + 14 * HOUR)["forecast_ids"][0]
    generate(db, cfg, origin=local_midnight(delivery - DAY) + 16 * HOUR)

    client = TestClient(create_app(cfg, db))
    response = client.get("/api/v1/forecast/comparison", params={"date": delivery.isoformat()})
    assert response.status_code == 200
    report = response.json()
    assert report["time_zone"] == "Europe/Copenhagen"
    assert len(report["intervals"]) == 25
    starts = [utc(period["start"]) for period in report["intervals"]]
    assert starts == list(hours_between(start, end))
    assert [hour.astimezone(COPENHAGEN).hour for hour in starts].count(2) == 2
    published, *older = report["series"]
    assert [row["calendar_days_before"] for row in older] == list(range(1, 8))
    assert all(p == {"eur_mwh": 90, "dkk_kwh": .675, "status": "official"} for p in published["values"])
    assert older[0]["values"][0]["status"] == "official"
    assert older[3]["forecast_id"] == latest
    assert older[3]["values"][0]["eur_mwh"] == 55
    assert older[3]["values"][0]["status"] == "predicted"
    assert older[5]["forecast_id"] == sixth
    assert older[4]["forecast_id"] is None and all(value is None for value in older[4]["values"])

    issued = client.get("/api/v1/forecast/comparison", params={"date": (delivery - 4 * DAY).isoformat(),
                                                                "mode": "issue", "model": "baseline"}).json()
    assert len(issued["intervals"]) == 193
    assert issued["series"][1]["forecast_id"] == latest
    observed = next(i for i, period in enumerate(issued["intervals"]) if utc(period["start"]) == start)
    assert issued["series"][0]["values"][observed]["eur_mwh"] == 90
    assert issued["series"][1]["values"][observed]["eur_mwh"] == 55


def test_recent_price_challenger_is_archived_without_replacing_baseline(db, cfg):
    origin = utc("2026-11-20T12:10Z")
    issue = floor_hour(origin)
    local_day = origin.astimezone(COPENHAGEN).date()
    history = local_midnight(local_day - 28 * DAY)
    change = local_midnight(local_day - 4 * DAY)
    today = local_midnight(local_day)
    with db.begin() as conn:
        store_prices(conn, hourly_prices(history, change, 35, origin - HOUR))
        store_prices(conn, hourly_prices(change, today, 135, origin - HOUR))
        store_prices(conn, hourly_prices(issue, issue + HOUR, 90, origin - HOUR))
        conn.execute(models.insert().values(
            version="baseline-recent-test", model_id=RECENT_BASELINE, created_at=origin - HOUR,
            parameters={}, evaluation={},
        ))
    assert len(generate(db, cfg, origin=origin)["forecast_ids"]) == 2
    client = TestClient(create_app(cfg, db))
    plain = client.get("/api/v1/forecast").json()
    recent = client.get("/api/v1/forecast", params={"model": RECENT_BASELINE}).json()
    assert plain["model_id"] == "baseline" and recent["is_champion"] is False
    assert plain["cycle_id"] == recent["cycle_id"]
    assert plain["points"][0]["eur_mwh"] == recent["points"][0]["eur_mwh"] == 90
    point = recent["points"][1]
    assert point["eur_mwh"] > plain["points"][1]["eur_mwh"]
    assert point["quality"]["recent_price_profile_applied"]
    assert all(recent["inputs"]["recent_price_days"][day] for day in point["input_ids"]["recent_price_days"])

    generate(db, cfg, origin=origin + HOUR)
    graph = client.get("/api/v1/forecast/series", params={"forecast_id": plain["id"]}).json()
    assert graph["cycle_id"] == plain["cycle_id"]
    assert {row["forecast_id"] for row in graph["series"]} == {plain["id"], recent["id"]}
    recent_curve = next(row for row in graph["series"] if row["model_id"] == RECENT_BASELINE)
    assert recent_curve["points"][0] == {"start": point["start"], "eur_mwh": point["eur_mwh"]}
    for curve in graph["series"]:
        assert all(issue < utc(row["start"]) < issue + 168 * HOUR for row in curve["points"])
    assert client.get("/api/v1/forecast/series", params={"forecast_id": "missing"}).status_code == 404


def test_error_coverage_and_pinball():
    result = aggregate([
        {"error": -100, "covered": False, "pinball": {"0.1": 1, "0.5": 4, "0.9": 2}},
        {"error": 0, "covered": True, "pinball": {"0.1": 3, "0.5": 6, "0.9": 4}},
        {"error": 20, "covered": None, "pinball": None},
    ])
    assert result["mae"] == 40
    assert result["large_errors"] == 1
    assert result["p10_p90_coverage"] == .5
    assert result["pinball"] == {"0.1": 2, "0.5": 5, "0.9": 3}
