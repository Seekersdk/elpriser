from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from statistics import mean, median

from .features import seasonal_prices
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight

RECENT_BASELINE = "baseline-recent"
LEVEL_BASELINE = "baseline-level"
HYBRID_BASELINE = "baseline-hybrid"
RECENT_DAYS = 3
PROFILE_DAYS = 28
SHORT_WEIGHT = .75
LONG_WEIGHT = .50


@dataclass(frozen=True)
class DeliveryDay:
    day: date
    level: float
    deviations: dict[int, float]
    price_ids: tuple[int, ...]


def recent_days(book, origin, proxy=False):
    """Use only complete Copenhagen delivery days visible at issuance."""
    day = origin.astimezone(COPENHAGEN).date()
    result = []
    for age in range(1, PROFILE_DAYS + 1):
        candidate = day - age * DAY
        start = local_midnight(candidate)
        end = local_midnight(candidate + DAY)
        observations = [(time, book.hour("DK1", time, origin, proxy))
                        for time in hours_between(start, end)]
        if any(quote is None for _, quote in observations):
            continue
        level = mean(quote.eur for _, quote in observations)
        grouped = defaultdict(list)
        for time, quote in observations:
            grouped[time.astimezone(COPENHAGEN).hour].append(quote.eur - level)
        result.append(DeliveryDay(candidate, level, {hour: mean(values) for hour, values in grouped.items()},
                                  tuple(ident for _, quote in observations for ident in quote.ids)))
    return result


def recent_prediction(days, baseline, origin, target, *, track=False):
    if baseline is None or len(days) < RECENT_DAYS:
        return baseline, ()
    local = target.astimezone(COPENHAGEN)
    is_weekend = local.weekday() >= 5
    shape_days = [row for row in days if (row.day.weekday() >= 5) == is_weekend
                  and local.hour in row.deviations]
    if len(shape_days) < 3:
        shape_days = [row for row in days if local.hour in row.deviations]
    if len(shape_days) < 3:
        return baseline, ()
    level_days = days[:RECENT_DAYS]
    level = median(row.level for row in level_days)
    shape = median(row.deviations[local.hour] for row in shape_days)
    lead = (target - floor_hour(origin)) / HOUR
    weight = SHORT_WEIGHT - (SHORT_WEIGHT - LONG_WEIGHT) * min(1, max(0, (lead - 48) / 120))
    used_days = tuple(sorted({row.day.isoformat() for row in (*level_days, *shape_days)})) if track else ()
    return baseline + weight * (level + shape - baseline), used_days


def level_adjustment(days):
    if len(days) < 7:
        return 0.0
    recent = median(row.level for row in days[:RECENT_DAYS])
    reference = median(row.level for row in days)
    return SHORT_WEIGHT * (recent - reference)


def hybrid_prediction(baseline, recent, origin, target):
    if baseline is None:
        return None
    lead = (target - floor_hour(origin)) / HOUR
    weight = min(1, max(0, (lead - 72) / 48))
    return baseline + weight * (recent - baseline)


def baseline_estimates(book, days, adjustment, origin, target, proxy=False):
    seasonal = seasonal_prices(book, origin, target, proxy)
    baseline = median(quote.eur for quote in seasonal) if seasonal else None
    recent, _ = recent_prediction(days, baseline, origin, target)
    level = baseline + adjustment if baseline is not None else None
    return baseline, recent, level, hybrid_prediction(baseline, recent, origin, target)
