from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel

from .intelligence import DailyAnalysis, EventInterpretation


class HistoryRow(BaseModel):
    id: str
    cycle_id: str
    model_version: str
    model_id: str
    created_at: datetime
    anchor: datetime
    start: datetime
    end: datetime
    is_champion: bool
    eur_mwh: float | None = None
    p10: float | None = None
    p50: float | None = None
    p90: float | None = None
    status: str | None = None
    lead_hours: float | None = None
    actual_eur_mwh: float | None = None
    error: float | None = None
    lead_day: int | None = None


class HistoryResponse(BaseModel):
    area: str
    target: datetime | None
    rows: list[HistoryRow]
    lead_comparisons: list[HistoryRow]


class ComparisonInterval(BaseModel):
    start: datetime
    end: datetime
    local_day: date


class ComparisonPrice(BaseModel):
    eur_mwh: float | None
    dkk_kwh: float | None
    status: Literal["official", "predicted", "missing"]


class ComparisonSeries(BaseModel):
    kind: Literal["official", "archive"]
    calendar_days_before: int | None = None
    forecast_id: str | None = None
    issued_at: datetime | None = None
    model_id: str | None = None
    model_version: str | None = None
    values: list[ComparisonPrice | None]


class ForecastComparisonResponse(BaseModel):
    area: str
    date: date
    mode: Literal["delivery", "issue"]
    time_zone: Literal["Europe/Copenhagen"] = "Europe/Copenhagen"
    intervals: list[ComparisonInterval]
    series: list[ComparisonSeries]


class ForecastCurvePoint(BaseModel):
    start: datetime
    eur_mwh: float


class ForecastCurve(BaseModel):
    forecast_id: str
    model_id: str
    model_version: str
    points: list[ForecastCurvePoint]


class ForecastCurvesResponse(BaseModel):
    cycle_id: str
    series: list[ForecastCurve]


class BatteryWindow(BaseModel):
    start: datetime
    end: datetime


class BatteryDecision(BaseModel):
    forecast_id: str
    model_id: str
    model_version: str
    charge: BatteryWindow | None
    discharge: BatteryWindow | None
    peak: BatteryWindow
    expected_spread: float
    mae: float | None
    realized_spread: float | None
    ideal_spread: float | None
    missed_spread: float | None
    peak_miss: float | None
    evaluated_at: datetime | None


class BatteryDay(BaseModel):
    day: date
    cycle_id: str | None
    issued_at: datetime | None
    hours: int
    status: Literal["pending", "scored", "different_actuals", "missing_plans", "missing_cycle"]
    missing_models: list[str]
    models: list[BatteryDecision]


class BatteryRank(BaseModel):
    model_id: str
    days: int
    mae: float
    realized_spread: float
    missed_spread: float
    peak_miss: float


class BatteryCoverage(BaseModel):
    model_id: str
    expected: int
    delivered: int
    evaluated: int


class BatteryResponse(BaseModel):
    lead_day: int | None
    coverage: list[BatteryCoverage]
    area: Literal["DK1"]
    unit: Literal["EUR/MWh"]
    window_hours: int
    eur_dkk: float
    model_ids: list[str]
    scored_days: int
    ranking: list[BatteryRank]
    days: list[BatteryDay]


class Metrics(BaseModel):
    n: int
    mae: float | None
    rmse: float | None
    large_errors: int
    p10_p90_coverage: float | None
    p10_p90_n: int
    pinball: dict[str, float] | None


class VersionMetrics(Metrics):
    version: str
    model_id: str


class LeadMetrics(Metrics):
    version: str
    start_hours: int


class TimelineMetrics(Metrics):
    version: str
    day: date


class DailyMetrics(BaseModel):
    rank_pairs: int
    rank_accuracy: float | None = None
    complete_runs: int
    cheapest_hit_rate: float | None = None
    most_expensive_hit_rate: float | None = None
    pair_probability_n: int
    pair_brier: float | None = None


class AccuracyResponse(BaseModel):
    by_version: list[VersionMetrics]
    lead_day: int | None
    lead_tolerance_hours: int | None
    large_error_threshold_eur_mwh: int
    delivery_days: int
    by_lead_band: list[LeadMetrics]
    timeline: list[TimelineMetrics]
    daily: DailyMetrics | None


class AnalysisRow(BaseModel):
    id: int
    local_day: date
    analysis_key: str
    created_at: datetime
    model: str
    prompt_version: str
    forecast_id: str
    event_ids: list[int]
    context: dict[str, Any]
    result: DailyAnalysis


class IntelligenceResponse(BaseModel):
    enabled: bool
    rows: list[AnalysisRow]


class ArticleRow(BaseModel):
    id: int
    source: str
    url: str
    title: str
    summary: str
    published_at: datetime | None
    retrieved_at: datetime
    digest: str


class EventRow(BaseModel):
    id: int
    article_id: int
    created_at: datetime
    model: str
    prompt_version: str
    source: str
    url: str
    title: str
    published_at: datetime | None
    retrieved_at: datetime
    result: EventInterpretation


class EventsResponse(BaseModel):
    rows: list[EventRow]
    news: list[ArticleRow]


class IndicatorRow(BaseModel):
    id: int
    source: str
    name: str
    area: str
    kind: str
    unit: str
    start: datetime
    end: datetime
    value: float | None
    issued_at: datetime | None
    published_at: datetime | None
    retrieved_at: datetime
    available_at: datetime
    availability_basis: str
    source_version: str | None
    quality: str


class IndicatorsResponse(BaseModel):
    rows: list[IndicatorRow]


class ModelRow(BaseModel):
    version: str
    model_id: str
    created_at: datetime
    artifact: str | None
    parameters: dict[str, Any]
    evaluation: dict[str, Any]


class ModelsResponse(BaseModel):
    champion: str | None
    rows: list[ModelRow]


class JobRow(BaseModel):
    id: int
    job: str
    started_at: datetime
    finished_at: datetime | None
    state: str
    detail: dict[str, Any] | None
    last_success: datetime | None


class LatestForecast(BaseModel):
    id: str
    created_at: datetime
    anchor: datetime


class HealthResponse(BaseModel):
    database: str
    worker: str
    heartbeat: dict[str, datetime] | None
    jobs: list[JobRow]
    latest_forecast: LatestForecast | None
