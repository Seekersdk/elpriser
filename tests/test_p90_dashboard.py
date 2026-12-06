import gzip
import json

from fastapi.testclient import TestClient
import pytest

from ems.api import create_app
from ems.p90_dashboard import Dashboard
from scripts.p90_dashboard import BOUNDS, MODELS, snapshot


def archive(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(row, f)


def test_paired_hours_and_pending_days(tmp_path):
    times = [f"2026-12-08T{h:02d}:00:00Z" for h in range(3)]
    def issue(day, cycle):
        return dict(day=day, cycle_id=cycle, recorded_at="2026-12-06T14:00:00Z",
                    unit="ore/kWh", threshold=300, starts_utc=times, models={m:dict(
                        discharge_index=1 if m==MODELS[0] else None,forecast_id=m,
                        raw=[50,350,301],recalibrated=[50,300,200],
                        plan=dict(discharge_start=times[1] if m==MODELS[0] else None),
                        window_mean=dict(raw=325.5,recalibrated=250) if m==MODELS[0] else None)
                    for m in MODELS})
    past=issue("2026-12-08","first")
    archive(tmp_path/"issues/2026-12-08.json.gz",past)
    pending=snapshot(tmp_path)
    assert pending["scored"]==0 and pending["days"][0]["models"][MODELS[0]]["actual_window"] is None
    archive(tmp_path/"issues/2026-12-09.json.gz",issue("2026-12-09","next"))
    counts=dict(observations=3,expensive=1,hits=1,false_alarms=0,misses=0)
    archive(tmp_path/"scores/2026-12-08.json.gz",dict(day=past["day"],cycle_id="first",actual_ore_kwh=[10,300,180],
        models={m:dict(forecast_id=m,actual_window=240 if m==MODELS[0] else None,
                       window={k:dict(counts,observations=1) for k in BOUNDS} if m==MODELS[0] else None,
                       hourly={k:counts for k in BOUNDS}) for m in MODELS}))
    r=Dashboard.model_validate(snapshot(tmp_path))
    assert (r.issued,r.scored)==(2,1) and not r.days[0].scored and r.days[1].scored
    pair=r.totals[MODELS[0]].discharge_hours
    assert (pair.raw.observations,pair.raw.hits,pair.raw.false_alarms)==(2,1,1)
    assert (pair.recalibrated.hits,pair.recalibrated.false_alarms)==(1,0)
    assert r.totals[MODELS[1]].discharge_hours.raw.observations==0
    assert [h.discharge for h in r.days[1].models[MODELS[0]].hours]==[False,True,True]


def test_empty_and_unavailable(db,cfg,tmp_path):
    with pytest.raises(FileNotFoundError):
        snapshot(tmp_path)
    (tmp_path/"issues").mkdir()
    assert Dashboard.model_validate(snapshot(tmp_path)).issued==0
    client=TestClient(create_app(cfg,db))
    assert client.get("/api/v1/p90-comparison").status_code==503

