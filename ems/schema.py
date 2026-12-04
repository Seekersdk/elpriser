from sqlalchemy import (
    JSON, Boolean, CheckConstraint, Column, Date, DateTime, Float, ForeignKey, ForeignKeyConstraint,
    Identity, Index, Integer, MetaData, String, Table, Text, UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()
json_type = JSON().with_variant(JSONB(), "postgresql")
timestamp = DateTime(timezone=True)

spike_records = Table(
    "spike_record", metadata,
    Column("seq", Integer, primary_key=True, autoincrement=False),
    Column("day", Date, nullable=False), Column("kind", String(8), nullable=False),
    Column("recorded_at", timestamp, nullable=False), Column("payload", json_type, nullable=False),
    UniqueConstraint("day", "kind"), CheckConstraint("kind IN ('issue', 'score')"),
)


def id_column():
    return Column("id", Integer, Identity(), primary_key=True)


prices = Table(
    "price_revision", metadata, id_column(),
    Column("source", String(64), nullable=False),
    Column("area", String(24), nullable=False),
    Column("start", timestamp, nullable=False),
    Column("end", timestamp, nullable=False),
    Column("resolution_minutes", Integer, nullable=False),
    Column("eur_mwh", Float), Column("dkk_mwh", Float),
    Column("published_at", timestamp), Column("retrieved_at", timestamp, nullable=False),
    Column("available_at", timestamp, nullable=False),
    Column("availability_basis", String(32), nullable=False),
    Column("quality", String(24), nullable=False),
    Column("source_version", String(128)),
    Column("digest", String(64), nullable=False),
    CheckConstraint('"end" > start AND resolution_minutes > 0'),
    Index("ix_price_lookup", "area", "start", "available_at"),
    Index("ix_price_latest_key", "source", "area", "start", "id"),
)
signals = Table(
    "signal_revision", metadata, id_column(),
    Column("source", String(64), nullable=False),
    Column("name", String(64), nullable=False),
    Column("area", String(24), nullable=False),
    Column("kind", String(24), nullable=False),
    Column("unit", String(24), nullable=False),
    Column("start", timestamp, nullable=False), Column("end", timestamp, nullable=False),
    Column("value", Float),
    Column("issued_at", timestamp), Column("published_at", timestamp),
    Column("retrieved_at", timestamp, nullable=False),
    Column("available_at", timestamp, nullable=False),
    Column("availability_basis", String(32), nullable=False),
    Column("source_version", String(128)),
    Column("quality", String(24), nullable=False),
    Column("digest", String(64), nullable=False, unique=True),
    CheckConstraint('"end" > start'),
    Index("ix_signal_lookup", "name", "area", "start", "available_at"),
)
jobs = Table(
    "job_attempt", metadata, id_column(),
    Column("job", String(80), nullable=False),
    Column("started_at", timestamp, nullable=False),
    Column("finished_at", timestamp),
    Column("state", String(24), nullable=False),
    Column("detail", json_type),
    Index("ix_job_lookup", "job", "id"),
)
state = Table(
    "worker_state", metadata, Column("key", String(100), primary_key=True),
    Column("value", json_type, nullable=False),
)
models = Table(
    "model_version", metadata,
    Column("version", String(48), primary_key=True),
    Column("model_id", String(40), nullable=False),
    Column("created_at", timestamp, nullable=False),
    Column("artifact", String(120)),
    Column("parameters", json_type, nullable=False),
    Column("evaluation", json_type, nullable=False),
)
champion = Table(
    "champion", metadata, Column("area", String(24), primary_key=True),
    Column("version", ForeignKey("model_version.version"), nullable=False),
    Column("selected_at", timestamp, nullable=False),
)
promotions = Table(
    "promotion", metadata, id_column(),
    Column("area", String(24), nullable=False),
    Column("version", ForeignKey("model_version.version"), nullable=False),
    Column("previous_version", ForeignKey("model_version.version")),
    Column("selected_at", timestamp, nullable=False),
    Column("reason", json_type, nullable=False),
)
runs = Table(
    "forecast_run", metadata,
    Column("id", String(36), primary_key=True),
    Column("cycle_id", String(36), nullable=False),
    Column("area", String(24), nullable=False),
    Column("model_version", ForeignKey("model_version.version"), nullable=False),
    Column("created_at", timestamp, nullable=False),
    Column("anchor", timestamp, nullable=False),
    Column("start", timestamp, nullable=False),
    Column("end", timestamp, nullable=False),
    Column("resolution_minutes", Integer, nullable=False),
    Column("is_champion", Boolean, nullable=False),
    Column("inputs", json_type, nullable=False),
    Column("summary", json_type, nullable=False),
    Index("ix_run_latest", "area", "created_at"),
)
points = Table(
    "forecast_point", metadata,
    Column("forecast_id", ForeignKey("forecast_run.id"), primary_key=True),
    Column("start", timestamp, primary_key=True),
    Column("end", timestamp, nullable=False),
    Column("lead_hours", Float, nullable=False),
    Column("hours_after_official", Integer, nullable=False),
    Column("status", String(20), nullable=False),
    Column("eur_mwh", Float), Column("dkk_kwh", Float),
    Column("p10", Float), Column("p50", Float), Column("p90", Float),
    Column("weekly_level", String(16)), Column("seasonal_level", String(16)),
    Column("quality", json_type, nullable=False),
    Column("input_ids", json_type, nullable=False),
    Index("ix_point_target", "start", "forecast_id"),
)
scores = Table(
    "forecast_score", metadata,
    Column("forecast_id", String(36), primary_key=True),
    Column("start", timestamp, primary_key=True),
    Column("evaluated_at", timestamp, nullable=False),
    Column("actual_eur_mwh", Float, nullable=False),
    Column("actual_price_ids", json_type, nullable=False),
    Column("error", Float, nullable=False),
    Column("covered", Boolean),
    Column("pinball", json_type),
    CheckConstraint("actual_eur_mwh IS NOT NULL"),
    Index("ix_score_target", "start"),
)
battery_plans = Table(
    "battery_plan", metadata,
    Column("forecast_id", ForeignKey("forecast_run.id"), primary_key=True),
    Column("day", Date, primary_key=True),
    Column("day_start", timestamp, nullable=False),
    Column("day_end", timestamp, nullable=False),
    Column("hours", Integer, nullable=False),
    Column("window_hours", Integer, nullable=False),
    Column("charge_start", timestamp),
    Column("discharge_start", timestamp),
    Column("peak_start", timestamp, nullable=False),
    Column("expected_spread", Float, nullable=False),
    CheckConstraint("(charge_start IS NULL) = (discharge_start IS NULL)"),
    Index("ix_battery_plan_day", "day"),
)
battery_scores = Table(
    "battery_score", metadata,
    Column("forecast_id", String(36), primary_key=True),
    Column("day", Date, primary_key=True),
    Column("evaluated_at", timestamp, nullable=False),
    Column("price_digest", String(64), nullable=False),
    Column("mae", Float, nullable=False),
    Column("realized_spread", Float, nullable=False),
    Column("ideal_spread", Float, nullable=False),
    Column("peak_miss", Float, nullable=False),
    ForeignKeyConstraint(("forecast_id", "day"), ("battery_plan.forecast_id", "battery_plan.day")),
)
articles = Table(
    "article_revision", metadata, id_column(),
    Column("source", Text, nullable=False), Column("url", Text, nullable=False),
    Column("title", Text, nullable=False), Column("summary", Text, nullable=False),
    Column("published_at", timestamp), Column("retrieved_at", timestamp, nullable=False),
    Column("digest", String(64), nullable=False, unique=True),
    Index("ix_article_date", "retrieved_at"),
)
events = Table(
    "market_event", metadata, id_column(),
    Column("article_id", ForeignKey("article_revision.id"), nullable=False),
    Column("created_at", timestamp, nullable=False),
    Column("model", String(80), nullable=False),
    Column("prompt_version", String(32), nullable=False),
    Column("result", json_type, nullable=False),
    UniqueConstraint("article_id", "model", "prompt_version"),
    Index("ix_event_date", "created_at"),
)
analyses = Table(
    "market_analysis", metadata, id_column(),
    Column("local_day", Date, nullable=False),
    Column("analysis_key", String(100), nullable=False, unique=True),
    Column("created_at", timestamp, nullable=False),
    Column("model", String(80), nullable=False),
    Column("prompt_version", String(32), nullable=False),
    Column("forecast_id", ForeignKey("forecast_run.id"), nullable=False),
    Column("event_ids", json_type, nullable=False),
    Column("context", json_type, nullable=False),
    Column("result", json_type, nullable=False),
)
