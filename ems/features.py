from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from statistics import mean, median

from sqlalchemy import or_, select

from .schema import prices, signals
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, utc
from .weather_time import DELIVERY_HOUR, OPEN_METEO, PRECEDING_HOUR, SOURCE_HOUR, delivery_start

NEIGHBORS = ("DK2", "DE", "NO2", "SE3", "SE4")
WEATHER = ("temperature_2m", "wind_speed_100m", "wind_direction_100m", "precipitation", "shortwave_radiation")
GRID = ("load_mw", "onshore_wind_mw", "offshore_wind_mw", "solar_mw")
INDICATORS = (
    ("ttf_front_eur_mwh", "EU", 10), ("eua_eur_t", "EU", 10),
    ("gas_storage_fill", "EU", 5), ("reservoir_fill", "NO2", 21),
)
FEATURE_NAMES = (
    "hour", "weekday", "month", "is_weekend", "lead",
    "baseline", "recent_complete_price", "previous_day_complete", "previous_week",
    *(f"same_delivery_lag_{hours}h" for hours in (24, 48, 72, 168, 336, 504, 672)),
    *(f"neighbor_previous_week_{zone}" for zone in NEIGHBORS),
    *WEATHER, *GRID, *(name for name, _, _ in INDICATORS),
)
NEWS_FEATURE = "news_direction_score"
MAX_LEAD = 216
QUARTER = timedelta(minutes=15)


def aware_row(row, fields):
    return {**row, **{field: utc(row[field], assume_utc=True) for field in fields if row[field] is not None}}


@dataclass(frozen=True)
class HourPrice:
    eur: float
    dkk: float | None
    ids: tuple[int, ...]
    proxy: bool


class PriceBook:
    def __init__(self, rows):
        self.by_time = defaultdict(list)
        self.ids = []
        for raw in rows:
            row = aware_row(raw, ("start", "end", "available_at", "retrieved_at"))
            self.by_time[row["area"], row["start"]].append(row)
            self.ids.append(row["id"])
        # Bound the optimization to a book lifetime, including one training invocation.
        self.hour = lru_cache(maxsize=220_000)(self._hour)
        self.baseline_fallback = lru_cache(maxsize=2_000)(self._baseline_fallback)

    @classmethod
    def load(cls, conn, start, end, as_of, areas, *, neighbor_start=None):
        query = select(prices).where(
            prices.c.start >= start, prices.c.start < end,
            prices.c.retrieved_at <= as_of, prices.c.area.in_(areas),
        )
        if neighbor_start:
            query = query.where(or_(prices.c.area == "DK1", prices.c.start >= neighbor_start))
        return cls(conn.execute(query.order_by(prices.c.id)).mappings())

    def native(self, area, start, cutoff, proxy=False):
        candidates = self.by_time.get((area, start), ())
        for row in reversed(candidates):
            visible = row["available_at"] if proxy else row["retrieved_at"]
            if max(visible, row["available_at"]) <= cutoff:
                return row
        return None

    def _hour(self, area, start, cutoff, proxy=False):
        first = self.native(area, start, cutoff, proxy)
        if first is None:
            return None
        if first["resolution_minutes"] == 60:
            rows = (first,)
        else:
            rows = (first, *(self.native(area, start + i * QUARTER, cutoff, proxy) for i in range(1, 4)))
            if any(row is None or row["resolution_minutes"] != 15 for row in rows):
                return None
        if any(row["eur_mwh"] is None for row in rows):
            return None
        dkk = mean(row["dkk_mwh"] for row in rows) if all(row["dkk_mwh"] is not None for row in rows) else None
        return HourPrice(mean(row["eur_mwh"] for row in rows), dkk, tuple(row["id"] for row in rows),
                         any(row["availability_basis"] == "settled_proxy" for row in rows))

    def _baseline_fallback(self, origin, target_hour, proxy):
        start = floor_hour(origin)
        examples = []
        for lag in range(1, 30 * 24 + 1):
            candidate = start - lag * HOUR
            if candidate.astimezone(COPENHAGEN).hour == target_hour:
                price = self.hour("DK1", candidate, origin, proxy)
                if price:
                    examples.append(price)
        return examples

    def has_delivery(self, target, cutoff, proxy=False):
        price = self.hour("DK1", target, cutoff, proxy)
        if price is None:
            return False
        return not price.proxy or target + HOUR <= cutoff


class SignalBook:
    def __init__(self, rows, *, weather_alignment=DELIVERY_HOUR):
        if weather_alignment not in (DELIVERY_HOUR, SOURCE_HOUR):
            raise ValueError(f"Unknown weather alignment: {weather_alignment}")
        self.weather_alignment = weather_alignment
        self.timelines = defaultdict(list)
        self._source_hours = defaultdict(list)
        self.ids = []
        for raw in rows:
            row = aware_row(raw, ("start", "end", "available_at"))
            if row["name"] in PRECEDING_HOUR:
                # Both views point at the same revision, with the original availability and ID.
                source_hour = row["start"]
                if row["source"] in OPEN_METEO:
                    row["start"] = delivery_start(row["name"], row["start"], row["source_version"])
                    row["end"] = row["start"] + HOUR
                    source_hour = row["end"]
                self._source_hours[row["name"], row["area"], source_hour, row["kind"]].append(row)
            key = row["name"], row["area"], row["start"], row["kind"]
            self.timelines[key].append(row)
            self.ids.append(row["id"])
        self.indicator = lru_cache(maxsize=4096)(self.indicator)

    @classmethod
    def load(cls, conn, start, end, as_of, *, training=False, weather_alignment=DELIVERY_HOUR):
        eligible_kind = or_(signals.c.kind.in_(("forecast", "indicator")),
                            (signals.c.area == "DE") & (signals.c.name == "load_mw") &
                            (signals.c.kind == "observation"))
        availability = [or_(
            signals.c.source != "open-meteo", signals.c.availability_basis == "run_plus_8h"
        )] if training else []
        return cls(conn.execute(select(signals).where(
            # Include boundary rows for both old source stamps and new delivery intervals.
            or_((signals.c.start >= start) & (signals.c.start < end),
                signals.c.source.in_(OPEN_METEO) & signals.c.name.in_(PRECEDING_HOUR) &
                (signals.c.start >= start - HOUR) & (signals.c.start < end + HOUR)),
            signals.c.retrieved_at <= as_of, signals.c.available_at <= as_of,
            eligible_kind, *availability,
            signals.c.name.in_((*WEATHER, *GRID, "de_industry_output_index", *(name for name, _, _ in INDICATORS))),
        ).order_by(signals.c.available_at, signals.c.id)).mappings(), weather_alignment=weather_alignment)

    def with_weather_alignment(self, mode):
        if mode not in (SOURCE_HOUR, DELIVERY_HOUR):
            raise ValueError(f"Unknown weather alignment: {mode}")
        if self.weather_alignment == mode:
            return self
        view = copy(self)
        view.weather_alignment = mode
        return view

    def at(self, name, area, target, origin, kind):
        index = self._source_hours if self.weather_alignment == SOURCE_HOUR and name in PRECEDING_HOUR else self.timelines
        for row in reversed(index.get((name, area, target, kind), ())):
            if row["available_at"] <= origin:
                return row
        return None

    def forecast(self, name, origin, target, *, area="DK1", kind="forecast"):
        if kind == "observation" and target + HOUR > origin:
            return ()
        first = self.at(name, area, target, origin, kind)
        if first is None or first["end"] - first["start"] == HOUR:
            return (first,) if first else ()
        step = first["end"] - target
        if step not in (QUARTER, 2 * QUARTER):
            return ()
        rows = tuple(self.at(name, area, target + i * step, origin, kind)
                     for i in range(HOUR // step))
        return rows if all(row and row["end"] - row["start"] == step for row in rows) else ()

    def indicator(self, name, area, origin, max_age_days):
        midnight = origin.replace(hour=0, minute=0, second=0, microsecond=0)
        for age in range(max_age_days + 1):
            row = self.at(name, area, midnight - age * DAY, origin, "indicator")
            if row:
                return row
        return None


def local_lag(target, days):
    return (target.astimezone(COPENHAGEN) - days * DAY).astimezone(target.tzinfo)


def seasonal_prices(book, origin, target, proxy=False):
    issue_hour = floor_hour(origin)
    similar = []
    for weeks in range(1, 5):
        lag = local_lag(target, 7 * weeks)
        candidate = book.hour("DK1", lag, origin, proxy) if lag < issue_hour else None
        if candidate:
            similar.append(candidate)
    return similar or book.baseline_fallback(origin, target.astimezone(COPENHAGEN).hour, proxy)


def feature_row(book, signals_book, origin, target, proxy=False, *, track=False, focus_germany=False):
    local = target.astimezone(COPENHAGEN)
    issue_hour = floor_hour(origin)
    price_ids, signal_ids, hypotheses = set(), set(), set()
    missing = []
    similar = seasonal_prices(book, origin, target, proxy)

    def price_value(price):
        if price is None:
            return None
        if track:
            price_ids.update(price.ids)
            if price.proxy:
                hypotheses.add("settled_proxy")
        return price.eur

    def lag_value(zone, timestamp):
        return price_value(book.hour(zone, timestamp, origin, proxy)) if timestamp < issue_hour else None

    def signal_value(name, rows):
        if not rows or any(row["value"] is None for row in rows):
            if track:
                missing.append(name)
                signal_ids.update(row["id"] for row in rows)
            return None
        if track:
            signal_ids.update(row["id"] for row in rows)
            hypotheses.update(row["availability_basis"] for row in rows if row["availability_basis"] != "first_seen")
        return mean(row["value"] for row in rows)

    baseline = median(price_value(row) for row in similar) if similar else None
    baseline_ids = sorted(price_ids) if track else []
    values = [
        local.hour, local.weekday(), local.month, int(local.weekday() >= 5),
        (target - issue_hour) / HOUR, baseline,
        lag_value("DK1", issue_hour - HOUR),
        lag_value("DK1", issue_hour - 24 * HOUR),
        lag_value("DK1", local_lag(target, 7)),
        *(lag_value("DK1", target - lag * HOUR) for lag in (24, 48, 72, 168, 336, 504, 672)),
        *(lag_value(zone, local_lag(target, 7)) if not focus_germany or zone == "DE" else None
          for zone in NEIGHBORS),
    ]
    for name in (*WEATHER, *GRID):
        values.append(signal_value(name, signals_book.forecast(name, origin, target)))
    for name, area, age in INDICATORS:
        row = None if focus_germany and name == "reservoir_fill" else signals_book.indicator(name, area, origin, age)
        values.append(signal_value(name, (row,) if row else ()))
    if track:
        missing = [name for name, value in zip(FEATURE_NAMES, values, strict=True) if value is None]
    return values, baseline, {"prices": sorted(price_ids), "signals": sorted(signal_ids),
                              "baseline_prices": baseline_ids}, {
        "missing_features": missing, "availability_assumptions": sorted(hypotheses),
    }
