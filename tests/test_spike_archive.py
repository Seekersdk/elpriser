from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select

from ems.api import create_app
from ems.schema import spike_records
from ems.spike_archive import store_batch


def sample(kind):
    common = dict(day="2026-03-29", recorded_at="2026-03-27T13:05:00Z", kind=kind)
    if kind == "issue":
        data = dict(
            cycle_id="daily",
            origin="2026-03-27",
            lead_days=2,
            forecast_created_at=common["recorded_at"],
            source_cutoff=common["recorded_at"],
            rules_version="v1",
            model_version="m1",
            original=True,
            wind_rest=False,
            score=0.1,
            threshold=0.05,
            reference_count=365,
            wind_fall_ms=-2,
            rest_change_gw=-1,
            missing_filter=False,
            features={},
            sources={},
            previous_cycle_id=None,
            gas_source=None,
            windows=[
                dict(
                    model="weather",
                    forecast_id="id",
                    start="2026-03-29T15:00:00Z",
                    end="2026-03-29T17:00:00Z",
                    charge_start="2026-03-29T02:00:00Z",
                    expected_ore_kwh=180,
                )
            ],
        )
        return dict(seq=1, **common, data=data)
    common["recorded_at"] = "2026-03-28T14:00:00Z"
    return dict(
        seq=2,
        **common,
        data=dict(
            cycle_id="daily",
            peak_ore_kwh=210,
            jump_ore_kwh=90,
            event=False,
            high=False,
            actual_windows={"weather": 200},
            source="fixture",
            price_sha256="hash",
            actual_eur_mwh=[200] * 23,
            previous_peak_eur_mwh=100,
        ),
    )


def test_archive_lifecycle(db, cfg):
    issue, outcome = sample("issue"), sample("score")
    api = TestClient(create_app(cfg, db))
    with db.begin() as conn:
        store_batch(conn, 0, [issue])
    (row,) = api.get("/api/v1/spike-warnings").json()
    assert row["outcome"] is None
    assert row["decision"]["original"] and not row["decision"]["wind_rest"]
    assert row["decision"]["windows"][0]["expected_ore_kwh"] == 180
    with db.begin() as conn:
        store_batch(conn, 0, [issue, outcome])
        store_batch(conn, 1, [outcome])
        assert conn.scalar(select(func.count()).select_from(spike_records)) == 2
    (row,) = api.get("/api/v1/spike-warnings?limit=1").json()
    assert row["evaluated_at"] and row["outcome"]["event"] is False
    assert row["outcome"]["actual_windows"] == {"weather": 200}
    with pytest.raises(ValueError, match="Conflicting"):
        with db.begin() as conn:
            store_batch(
                conn, 0, [{**issue, "data": {**issue["data"], "wind_rest": True}}]
            )


def test_archive_gaps_unmatched_and_access(db, cfg):
    with db.begin() as conn:
        with pytest.raises(ValueError, match="Gap"):
            store_batch(conn, 0, [sample("score")])
        with pytest.raises(ValueError, match="Unmatched"):
            store_batch(conn, 1, [sample("score")])
    secure = cfg.model_copy(update={"allow_unauthenticated": False})
    client = TestClient(create_app(secure, db))
    assert client.get("/api/v1/spike-warnings").status_code == 401
