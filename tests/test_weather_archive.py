from types import SimpleNamespace

from sqlalchemy import select

from ems.features import FEATURE_NAMES, QUARTER, SignalBook
from ems.forecast import generate
from ems.schema import models, points, promotions, runs, signals
from ems.sources import ARCHIVE_RELEASE_LAG, WEATHER_FIELDS, backfill_weather, missing_weather_hours, signal, store_prices, weather
from ems.timebase import DAY, HOUR, utc
from ems.weather_time import DELIVERY_HOUR, INTERVAL_SUFFIX, SOURCE_HOUR
from scripts.analyze_dk1_drivers import WEATHER_POINTS, delivery_weather
from test_market import price


def test_partial_archive_is_repaired_and_complete_run_skips_http(db, cfg, monkeypatch):
    run = utc("2026-02-01T00:00Z")
    start = run + ARCHIVE_RELEASE_LAG
    hours = [(start + i * HOUR).isoformat() for i in range(169)]
    replies = []
    for _ in range(3):
        replies.append({"hourly": {"time": hours, **{name: [1.] * len(hours) for name in WEATHER_FIELDS}}})
    replies[0]["hourly"]["shortwave_radiation"][-1] = None
    # A missing hour in one region cannot be replaced by a duplicate from another hour.
    replies[1]["hourly"]["time"] = [*hours[:75], hours[74], *hours[76:]]
    calls = []

    def get(self, url, *, params):
        calls.append(url)
        return SimpleNamespace(json=lambda: replies)

    monkeypatch.setattr("ems.sources.HTTP.get", get)
    monkeypatch.setattr("ems.sources.sleep", lambda _: None)

    def backfill():
        return backfill_weather(db, cfg, run, run + DAY, 1)

    first = backfill()
    assert first["state"] == "partial" and first["runs_imported"] == 0
    assert first["errors"][0]["missing_hours_by_field"] == {
        "DK1/shortwave_radiation": 1, **{f"DE_NORTH/{name}": 1 for name in WEATHER_FIELDS},
    }
    # The retry supplies only the missing source timestamps.
    for reply in replies:
        reply["hourly"] = {"time": [hours[75], hours[-1]], **{name: [0., 0.] for name in WEATHER_FIELDS}}
    assert backfill()["runs_imported"] == 1
    assert backfill()["runs_skipped"] == 1
    assert len(calls) == 2
    with db.connect() as conn:
        assert not missing_weather_hours(conn, cfg, run)
        other = cfg.model_copy(update={"weather_latitude": cfg.weather_latitude + 1})
        assert len(missing_weather_hours(conn, other, run)) == 168 * len(WEATHER_FIELDS)


def test_solar_and_rain_normalized_once_in_mixed_archive(db, cfg, monkeypatch):
    run = utc("2026-10-24T18:00Z")
    available = run + ARCHIVE_RELEASE_LAG
    target = run + DAY
    monkeypatch.setattr("ems.sources.utcnow", lambda: target + DAY)
    times = (target, target + HOUR)
    page = {"hourly": {"time": [ts.isoformat() for ts in times], "shortwave_radiation": [11., 95.],
                       "precipitation": [4., 0.], "temperature_2m": [7., 8.]}}
    http = SimpleNamespace(get=lambda url, params: SimpleNamespace(json=lambda: [page] * 3))
    parsed = weather(http, cfg, run=run)
    solar = [r for r in parsed if r["area"] == "DK1" and r["name"] == "shortwave_radiation"]
    assert [r["start"] for r in solar] == [target - HOUR, target]
    assert all(r["issued_at"] == run and r["available_at"] == available for r in solar)
    assert all(r["source_version"].endswith(INTERVAL_SUFFIX) for r in solar)

    # The first vintage is a legacy row backfilled after delivery. A later live revision
    # stores the physical interval and becomes visible only when actually received.
    base_version = solar[0]["source_version"].removesuffix(INTERVAL_SUFFIX)
    old = [signal("open-meteo", "shortwave_radiation", "DK1", "forecast", "W/m2",
                  ts, ts + HOUR, value, target + DAY, issued=run, available=available,
                  basis="run_plus_8h", version=base_version) for ts, value in zip(times, (3., 47.), strict=True)]
    revised = signal("open-meteo", "shortwave_radiation", "DK1", "forecast", "W/m2",
                     target, target + HOUR, 110., available + HOUR, version="live" + INTERVAL_SUFFIX)
    with db.begin() as conn:
        conn.execute(signals.insert(), old)
        old_ids = conn.scalars(select(signals.c.id).order_by(signals.c.id)).all()
        book = SignalBook.load(conn, target, target + HOUR, target + DAY, training=True)
        assert book.forecast("shortwave_radiation", available - HOUR, target) == ()
        current, = book.forecast("shortwave_radiation", available, target)
        assert (current["value"], current["id"]) == (47., old_ids[1])
        control, = book.with_weather_alignment(SOURCE_HOUR).forecast("shortwave_radiation", available, target)
        assert (control["value"], control["id"]) == (3., old_ids[0])
        conn.execute(signals.insert(), [*parsed, revised])
        mixed = SignalBook.load(conn, target, target + HOUR, target + 20 * DAY)
        assert mixed.forecast("shortwave_radiation", available, target)[0]["value"] == 95.
        assert mixed.forecast("shortwave_radiation", available + HOUR, target)[0]["value"] == 110.
        legacy = mixed.with_weather_alignment(SOURCE_HOUR)
        assert legacy.forecast("shortwave_radiation", available + HOUR, target)[0]["value"] == 11.
        assert legacy.forecast("precipitation", available, target)[0]["value"] == 4.
        assert mixed.forecast("precipitation", available, target)[0]["value"] == 0.
        for view in (legacy, mixed, legacy.with_weather_alignment(DELIVERY_HOUR)):
            assert view.forecast("temperature_2m", available, target)[0]["value"] == 7.


def test_observation_midnight_fetches_end_stamp_and_keeps_delivery_range(cfg):
    start = utc("2026-10-25T23:00Z")
    end = start + HOUR

    def get(url, params):
        assert params["end_date"] == "2026-10-26"
        return SimpleNamespace(json=lambda: {"hourly": {
            "time": [start.isoformat(), end.isoformat()], "temperature_2m": [7., 8.],
            "shortwave_radiation": [3., 0.], "precipitation": [9., 2.],
        }})

    rows = weather(SimpleNamespace(get=get), cfg, start=start, end=end)
    assert all(r["start"] == start and r["end"] == end and r["kind"] == "observation" for r in rows)
    values = {r["name"]: r["value"] for r in rows}
    assert (values["temperature_2m"], values["shortwave_radiation"], values["precipitation"]) == (7., 0., 2.)


def test_annual_driver_study_aligns_existing_era5_cache():
    stamp = utc("2026-10-25T01:00Z")
    raw = {stamp: [7., 10., 3., 1.] * len(WEATHER_POINTS),
           stamp + HOUR: [8., 11., 20., 2.] * len(WEATHER_POINTS)}
    assert delivery_weather(raw, stamp) == [7., 10., 20., 2.] * len(WEATHER_POINTS)
    assert delivery_weather(raw, stamp + HOUR) == [8., 11., None, None] * len(WEATHER_POINTS)


def test_existing_champion_and_new_candidate_use_their_own_input_alignment(db, cfg, monkeypatch):
    origin = utc("2026-11-20T14:00Z")
    target = origin + HOUR
    with db.begin() as conn:
        store_prices(conn, [price(target - 7 * DAY + q * QUARTER) for q in range(4)])
        conn.execute(signals.insert(), [
            signal("open-meteo", "shortwave_radiation", "DK1", "forecast", "W/m2",
                   start, start + HOUR, value, origin, version="run" + INTERVAL_SUFFIX)
            for start, value in ((target - HOUR, 110.), (target, 230.))
        ])
        for version, age, params in (("old", 2, {}), ("new", 1, {"weather_alignment": DELIVERY_HOUR})):
            conn.execute(models.insert().values(version=version, model_id="lightgbm", created_at=origin - age * DAY,
                                                parameters=params, evaluation={}))
        conn.execute(promotions.insert().values(area="DK1", version="old", selected_at=origin - DAY, reason={}))

    column = FEATURE_NAMES.index("shortwave_radiation")
    monkeypatch.setattr("ems.forecast.get_booster", lambda _: SimpleNamespace(
        predict=lambda matrix, num_threads: matrix[:, column]))
    generate(db, cfg, origin=origin)
    with db.connect() as conn:
        entries = conn.execute(select(runs.c.model_version, runs.c.inputs, points.c.eur_mwh, points.c.input_ids)
                               .join(points, points.c.forecast_id == runs.c.id)
                               .where(points.c.start == target, runs.c.model_version.in_(("new", "old"))))
        results = {version: (inputs["weather_alignment"], value, ids["signals"]) for version, inputs, value, ids in entries}
        ids = conn.scalars(select(signals.c.id).order_by(signals.c.id)).all()
    assert results == {"new": (DELIVERY_HOUR, 230., [ids[1]]), "old": (SOURCE_HOUR, 110., [ids[0]])}
