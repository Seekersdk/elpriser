"""Authenticated dashboard contract for the AI server's private read-only feed."""
from datetime import date
from pathlib import Path
import ssl
from typing import Literal
from urllib.parse import urljoin

import httpx
from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, ValidationError


class BoundPair(BaseModel):
    raw: float
    recalibrated: float


class PriceHour(BoundPair):
    start: AwareDatetime
    actual: float | None
    discharge: bool


class ModelDay(BaseModel):
    discharge_start: AwareDatetime | None
    window_mean: BoundPair | None
    actual_window: float | None
    hours: list[PriceHour]


ModelName = Literal["chronos-weather", "chronos-de-restload"]


class DeliveryDay(BaseModel):
    day: date
    issued_at: AwareDatetime
    scored: bool
    models: dict[ModelName, ModelDay]


class Counts(BaseModel):
    observations: int
    expensive: int
    hits: int
    false_alarms: int
    misses: int


class Comparison(BaseModel):
    raw: Counts
    recalibrated: Counts


class ModelTotals(BaseModel):
    hourly: Comparison
    discharge_hours: Comparison
    window: Comparison


class Dashboard(BaseModel):
    issued: int
    scored: int
    threshold_ore_kwh: float
    days: list[DeliveryDay]
    totals: dict[ModelName, ModelTotals]


def fetch_dashboard(feed_url):
    if not feed_url.startswith("https://"):
        raise HTTPException(503, "Private P90 feed is not configured")
    context = ssl.create_default_context(cafile=str(Path(__file__).with_name("artifacts")/"spike-feed.pem"))
    try:
        with httpx.Client(verify=context, timeout=5, trust_env=False) as client:
            response = client.get(urljoin(feed_url, "/v1/p90-dashboard"))
            response.raise_for_status()
            return Dashboard.model_validate_json(response.content)
    except (httpx.HTTPError, ValidationError) as exc:
        raise HTTPException(503, "Private P90 feed unavailable") from exc

