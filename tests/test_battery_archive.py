from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from ems.api import create_app
from ems.battery import COMPARISON_MODELS, plan_rows, score_battery_pending
from ems.forecast import generate
from ems.schema import battery_plans, battery_scores, models, runs, scores
from ems.sources import store_prices
from ems.timebase import DAY, HOUR, hours_between, local_midnight
from test_forecast_api import hourly_prices


def points_for(day, expensive_at=9):
    start, end = local_midnight(day), local_midnight(day + DAY)
    return [dict(start=hour, end=hour + HOUR, status="predicted", lead_hours=24 + i, input_ids={},
                 eur_mwh=100 if expensive_at <= i < expensive_at + 2 else 20)
            for i, hour in enumerate(hours_between(start, end))]


def test_plan_requires_a_complete_predicted_local_day():
    for day, hours in ((date(2026, 3, 29), 23), (date(2026, 10, 25), 25)):
        points = points_for(day)
        plan, = plan_rows("wind", points)
        assert plan["hours"] == hours
        assert plan["charge_start"] == points[0]["start"]
        assert plan["discharge_start"] == plan["peak_start"] == points[9]["start"]
        assert plan["expected_spread"] == 80
        assert not plan_rows("missing", points[1:])
        points[5]["input_ids"] = {"partial_official_prices": [1]}
        assert not plan_rows("partial", points)
        points[5].update(status="official", input_ids={})
        assert not plan_rows("known", points)
    idle, = plan_rows("flat", points_for(date(2026, 12, 4), expensive_at=40))
    assert idle["charge_start"] is idle["discharge_start"] is None
    assert idle["expected_spread"] == 0


def test_live_generation_archives_plans_in_each_run(db, cfg):
    day = date(2026, 12, 1)
    start = local_midnight(day)
    origin = start + HOUR / 2
    with db.begin() as conn:
        store_prices(conn, hourly_prices(start - 20 * DAY, start - DAY, 50, start - DAY))
        store_prices(conn, hourly_prices(start, start + DAY, 45, start - HOUR))
    first = generate(db, cfg, origin=origin)
    second = generate(db, cfg, origin=origin + HOUR / 4)
    with db.connect() as conn:
        rows = conn.execute(select(battery_plans).where(battery_plans.c.day == day + DAY)).mappings().all()
        assert {row["forecast_id"] for row in rows} == set(first["forecast_ids"] + second["forecast_ids"])
        assert all(row["charge_start"] is None for row in rows)
        assert not conn.scalar(select(func.count()).select_from(battery_plans).where(battery_plans.c.day == day))


@pytest.mark.parametrize("newer_offset", [1, 3])
def test_scoring_and_api_compare_same_issue_cycle(db, cfg, monkeypatch, newer_offset):
    day = date(2026, 10, 25)
    start, end = local_midnight(day), local_midnight(day + DAY)
    issued = start - DAY - HOUR
    monkeypatch.setattr("ems.api.utcnow", lambda: end + HOUR)
    actual = points_for(day, expensive_at=11)
    pending = []
    with db.begin() as conn:
        for i, model_id in enumerate(COMPARISON_MODELS):
            conn.execute(models.insert().values(version=model_id, model_id=model_id, created_at=issued,
                                                parameters={}, evaluation={}))
            for cycle in (("complete", "newer") if i == 0 else ("complete",)):
                forecast_id = f"{cycle}:{i}"
                conn.execute(runs.insert().values(id=forecast_id, cycle_id=cycle, area="DK1", model_version=model_id,
                                                  created_at=issued + (newer_offset * HOUR if cycle == "newer" else HOUR * 0),
                                                  anchor=issued, start=start, end=end, resolution_minutes=60,
                                                  is_champion=False, inputs={}, summary={}))
                forecast = points_for(day, expensive_at=11 if i == 1 else 9)
                conn.execute(battery_plans.insert(), plan_rows(forecast_id, forecast))
                for estimate, truth in zip(forecast, actual):
                    pending.append(dict(forecast_id=forecast_id, start=truth["start"], evaluated_at=issued + HOUR,
                                        actual_eur_mwh=truth["eur_mwh"], actual_price_ids=[],
                                        error=estimate["eur_mwh"] - truth["eur_mwh"]))
        conn.execute(scores.insert(), [row for row in pending if row["start"] != end - HOUR])
    assert score_battery_pending(db) == 0
    client = TestClient(create_app(cfg, db))
    response = client.get("/api/v1/forecast/battery")
    assert response.status_code == 200
    assert response.json()["days"][0]["status"] == "pending"
    assert response.json()["ranking"] == []
    with db.begin() as conn:
        conn.execute(scores.insert(), [row for row in pending if row["start"] == end - HOUR])
    assert score_battery_pending(db) == len(COMPARISON_MODELS) + 1
    assert score_battery_pending(db) == 0
    report = client.get("/api/v1/forecast/battery").json()
    assert report["scored_days"] == 1
    assert report["days"][0]["cycle_id"] == "complete"
    assert report["days"][0]["hours"] == 25
    assert report["ranking"][0]["model_id"] == COMPARISON_MODELS[1]
    assert report["ranking"][0]["realized_spread"] == 80
    assert report["ranking"][1]["missed_spread"] == 80
    assert report["ranking"][1]["peak_miss"] == 80
    assert report["ranking"][1]["mae"] == 4 * 80 / 25
    fixed = client.get("/api/v1/forecast/battery", params={"lead_day": 1}).json()
    chosen = next(row for row in fixed["days"] if row["day"] == day.isoformat())
    if newer_offset == 1:
        assert chosen["cycle_id"] == "newer" and chosen["status"] == "missing_plans"
        assert chosen["missing_models"] == list(COMPARISON_MODELS[1:])
        assert fixed["scored_days"] == 0 and not fixed["ranking"]
        assert fixed["coverage"][1]["delivered"] == 0
    else:
        assert chosen["cycle_id"] == "complete" and chosen["status"] == "scored"
        assert fixed["ranking"] == report["ranking"]
        assert fixed["coverage"][1]["delivered"] == 1
    assert chosen["hours"] == 25
    assert fixed["coverage"][0]["evaluated"] == fixed["coverage"][0]["delivered"] == 1
    assert any(row["status"] == "missing_cycle" for row in fixed["days"])
    assert fixed["coverage"][0]["expected"] == 2
    for lead in (2, 3, 5, 7):
        data = client.get("/api/v1/forecast/battery", params={"lead_day": lead}).json()
        assert data["lead_day"] == lead
        assert day.isoformat() not in [row["day"] for row in data["days"]]
    assert client.get("/api/v1/forecast/battery", params={"lead_day": 4}).status_code == 422
    with db.connect() as conn:
        assert conn.scalar(select(func.count()).select_from(battery_scores)) == len(COMPARISON_MODELS) + 1
