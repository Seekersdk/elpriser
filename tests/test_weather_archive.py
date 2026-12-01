from types import SimpleNamespace

from ems.sources import ARCHIVE_RELEASE_LAG, WEATHER_FIELDS, backfill_weather, missing_weather_hours
from ems.timebase import DAY, HOUR, utc


def test_partial_archive_is_repaired_and_complete_run_skips_http(db, cfg, monkeypatch):
    run = utc("2026-02-01T00:00Z")
    start = run + ARCHIVE_RELEASE_LAG
    hours = [(start + i * HOUR).isoformat() for i in range(168)]
    replies = []
    for _ in range(3):
        replies.append({"hourly": {"time": hours, **{name: [1.] * 168 for name in WEATHER_FIELDS}}})
    replies[0]["hourly"]["shortwave_radiation"][-1] = None
    # A missing hour in one region cannot be replaced by a duplicate from another hour.
    replies[1]["hourly"]["time"] = [hours[0], *hours[:-1]]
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
    # The retry supplies only the missing hour. Stored values must survive a sparse response.
    for reply in replies:
        reply["hourly"] = {"time": hours[-1:], **{name: [0.] for name in WEATHER_FIELDS}}
    assert backfill()["runs_imported"] == 1
    assert backfill()["runs_skipped"] == 1
    assert len(calls) == 2
    with db.connect() as conn:
        assert not missing_weather_hours(conn, cfg, run)
        other = cfg.model_copy(update={"weather_latitude": cfg.weather_latitude + 1})
        assert len(missing_weather_hours(conn, other, run)) == 168 * len(WEATHER_FIELDS)
