from fastapi.testclient import TestClient
from sqlalchemy import select

from ems.api import create_app
from ems.evaluate import score_pending
from ems.forecast import generate
from ems.germany import REQUIRED_WEATHER
from ems.restload import GAS_FEATURES, RESTLOAD_MODEL, register_model
from ems.schema import scores, signals
from ems.sources import WEATHER_AREAS, persist_signals, signal, store_prices
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc
from test_forecast_api import hourly_prices


def test_restload_archives_its_own_predictions_and_scores(db, cfg, monkeypatch):
    origin = utc("2026-11-20T20:15Z")
    issue = floor_hour(origin)
    target = issue + HOUR
    fetched = origin - HOUR
    monkeypatch.setattr("ems.restload.utcnow", lambda: fetched)
    first = register_model(db, cfg)
    assert first["installed"]
    assert register_model(db, cfg) == {**first, "installed": False}

    with db.begin() as conn:
        store_prices(conn, hourly_prices(issue - 29 * DAY, issue - DAY, 55, fetched))
        store_prices(conn, hourly_prices(issue, target, 80, fetched))
    values = (7, 11, 0)
    persist_signals(db, [
        signal("open-meteo", name, area, "forecast", "test", t, t + HOUR, value, fetched)
        for t in hours_between(target, target + 168 * HOUR)
        for area in WEATHER_AREAS
        for name, value in zip(REQUIRED_WEATHER, values, strict=True)
    ])

    client = TestClient(create_app(cfg, db))
    archived = generate(db, cfg, origin=origin)
    missing = client.get("/api/v1/forecast", params={"model": RESTLOAD_MODEL}).json()
    assert missing["points"][0]["status"] == "official"
    assert missing["points"][1]["status"] == "missing"
    assert GAS_FEATURES[0] in missing["points"][1]["quality"]["missing_features"]

    gas_day = origin.astimezone(COPENHAGEN).date() - 2 * DAY
    start, end = local_midnight(gas_day), local_midnight(gas_day + DAY)
    gas_id_column = select(signals.c.id).where(signals.c.name == GAS_FEATURES[0], signals.c.value == 35)
    persist_signals(db, [
        signal("eds:GasDailyBalancingPrice", GAS_FEATURES[0], "DE", "indicator", "EUR/MWh", start, end, 35, fetched),
        signal("eds:GasDailyBalancingPrice", GAS_FEATURES[0], "DE", "indicator", "EUR/MWh", start, end, 120,
               origin + HOUR, available=fetched),
    ])
    with db.connect() as conn:
        known_gas = conn.scalar(gas_id_column)
    result = generate(db, cfg, origin=origin + HOUR / 10)
    response = client.get("/api/v1/forecast", params={"model": RESTLOAD_MODEL})
    assert response.status_code == 200
    run = response.json()
    champion = client.get("/api/v1/forecast").json()
    assert run["model_version"] == first["version"]
    assert run["id"] in result["forecast_ids"] and run["id"] not in archived["forecast_ids"]
    assert run["cycle_id"] == champion["cycle_id"]
    assert champion["model_id"] == "baseline" and run["is_champion"] is False
    official, *predicted = run["points"]
    assert official["official_at_issue"] and official["eur_mwh"] == 80
    assert len(predicted) == 168 and all(p["status"] == "predicted" for p in predicted)
    for point in predicted:
        assert point["quality"]["restload_model_applied"]
        assert point["quality"]["the_gas_eur_mwh"] == 35
        assert point["input_ids"]["restload_signals"] == [known_gas]
        assert point["p10"] is None and point["p90"] is None

    with db.begin() as conn:
        store_prices(conn, hourly_prices(target, target + HOUR, 90, origin + 2 * HOUR))
    assert score_pending(db)["matched"] == 3
    with db.connect() as conn:
        score = conn.execute(select(scores).where(scores.c.forecast_id == run["id"])).mappings().one()
    assert score["actual_eur_mwh"] == 90
    assert score["error"] == predicted[0]["eur_mwh"] - 90
    saved = client.get("/api/v1/forecast", params={"forecast_id": missing["id"]}).json()
    assert saved["points"][1]["status"] == "missing"
