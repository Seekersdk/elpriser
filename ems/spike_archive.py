"""Persist the private AI feed independently of dashboard availability."""

from datetime import date, datetime
from pathlib import Path
import ssl
from typing import Literal
import httpx
from pydantic import AwareDatetime, BaseModel, Field, model_validator
from sqlalchemy import func, select
from .db import insert_once
from .timebase import utc
from .schema import spike_records


class Window(BaseModel):
    model: str
    forecast_id: str
    start: AwareDatetime | None
    end: AwareDatetime | None
    charge_start: AwareDatetime | None
    expected_ore_kwh: float | None


class Decision(BaseModel):
    cycle_id: str
    origin: date
    lead_days: Literal[2]
    forecast_created_at: AwareDatetime
    source_cutoff: AwareDatetime
    rules_version: str
    model_version: str
    original: bool | None
    wind_rest: bool | None
    score: float | None
    threshold: float
    reference_count: int
    wind_fall_ms: float | None
    rest_change_gw: float | None
    missing_filter: bool
    features: dict[str, float | None]
    gas_source: dict | None
    sources: dict
    previous_cycle_id: str | None
    windows: list[Window]


class Outcome(BaseModel):
    cycle_id: str
    peak_ore_kwh: float
    jump_ore_kwh: float
    event: bool
    high: bool
    actual_windows: dict[str, float | None]
    source: str
    price_sha256: str
    actual_eur_mwh: list[float] = Field(min_length=23, max_length=25)
    previous_peak_eur_mwh: float


class Record(BaseModel):
    seq: int = Field(gt=0)
    day: date
    kind: Literal["issue", "score"]
    recorded_at: AwareDatetime
    data: Decision | Outcome

    @model_validator(mode="after")
    def check_kind(self):
        if (self.kind == "issue") != isinstance(self.data, Decision):
            raise ValueError("Wrong spike archive record type")
        return self


class ArchiveDay(BaseModel):
    day: date
    created_at: AwareDatetime
    decision: Decision
    evaluated_at: AwareDatetime | None
    outcome: Outcome | None


def store_batch(conn, after, rows):
    for seq, raw in enumerate(rows, after + 1):
        row = Record.model_validate(raw)
        if row.seq != seq:
            raise ValueError("Gap in spike archive")
        if row.kind == "score":
            issue = conn.scalar(
                select(spike_records.c.payload).where(
                    spike_records.c.day == row.day, spike_records.c.kind == "issue"
                )
            )
            if not issue or issue["cycle_id"] != row.data.cycle_id:
                raise ValueError("Unmatched spike score")
        data = dict(
            seq=seq,
            day=row.day,
            kind=row.kind,
            recorded_at=row.recorded_at,
            payload=row.data.model_dump(mode="json"),
        )
        insert_once(conn, spike_records, [data])
        archived = (
            conn.execute(select(spike_records).where(spike_records.c.seq == seq))
            .mappings()
            .one()
        )
        if (
            archived["day"],
            archived["kind"],
            archived["payload"],
            utc(archived["recorded_at"], assume_utc=True),
        ) != (row.day, row.kind, data["payload"], row.recorded_at):
            raise ValueError("Conflicting spike archive record")


def sync(engine, url):
    context = ssl.create_default_context(
        cafile=str(Path(__file__).with_name("artifacts") / "spike-feed.pem")
    )
    with engine.connect() as conn:
        after = conn.scalar(select(func.max(spike_records.c.seq))) or 0
    with httpx.Client(verify=context, timeout=10, trust_env=False) as client:
        response = client.get(url, params={"after": after})
        response.raise_for_status()
        rows = response.json()["records"]
    with engine.begin() as conn:
        store_batch(conn, after, rows)
    return {"state": "ok", "inserted": len(rows), "sequence": after + len(rows)}


def history(conn, limit):
    decisions = (
        conn.execute(
            select(spike_records)
            .where(spike_records.c.kind == "issue")
            .order_by(spike_records.c.day.desc())
            .limit(limit)
        )
        .mappings()
        .all()
    )
    outcomes = {
        r["day"]: r
        for r in conn.execute(
            select(spike_records).where(
                spike_records.c.kind == "score",
                spike_records.c.day.in_([r["day"] for r in decisions]),
            )
        ).mappings()
    }
    return [
        dict(
            day=r["day"],
            created_at=utc(r["recorded_at"], assume_utc=True),
            decision=r["payload"],
            evaluated_at=utc(outcomes[r["day"]]["recorded_at"], assume_utc=True)
            if r["day"] in outcomes
            else None,
            outcome=outcomes[r["day"]]["payload"] if r["day"] in outcomes else None,
        )
        for r in decisions
    ]
