from datetime import date

from sqlalchemy import select

from ems import worker
from ems.schema import jobs
from ems.timebase import utc


def test_weekly_study_archives_its_result_and_uses_mature_local_issue_dates(db, cfg, monkeypatch):
    now = utc("2026-12-27T23:30:00Z")  # Monday in Copenhagen
    monkeypatch.setattr(worker, "utcnow", lambda: now)
    calls = []

    def replay(conn, split, fit_days, holdout_days, as_of, rate, threads):
        calls.append((split, fit_days, holdout_days, as_of))
        return {"state": "insufficient_archive" if len(calls) == 1 else "scored"}

    monkeypatch.setattr(worker, "replay_weather_curve", replay)
    for _ in range(2):
        worker.weekly_weather_curve_study(db, cfg)
    with db.connect() as conn:
        history = conn.execute(select(jobs).where(jobs.c.job == "weather-curve-study")
                               .order_by(jobs.c.id)).mappings().all()
    assert calls == [(date(2026, 12, 13), 42, 7, now)] * 2
    assert [row["state"] for row in history] == ["insufficient_data", "ok"]
    assert [row["detail"]["report"]["state"] for row in history] == ["insufficient_archive", "scored"]
