"""Inputs for the DK1 published-price-curve experiment, in EUR/MWh."""

from dataclasses import dataclass
from datetime import date, datetime
from statistics import mean

from .features import PriceBook
from .timebase import COPENHAGEN, DAY, hours_between, local_midnight, utc


CURVE_FEATURES = (
    "known_dk1_mean_eur_mwh",
    "known_dk1_hour_eur_mwh",
    "known_dk1_evening_peak_eur_mwh",
    "known_curve_days_before_target",
)
SPREAD_FEATURES = ("known_dk1_de_mean_spread_eur_mwh", "known_dk1_de_hour_spread_eur_mwh")


@dataclass(frozen=True)
class KnownCurve:
    day: date
    mean_price: float
    hourly_prices: dict[int, float]
    evening_peak: float
    mean_spread: float | None
    hourly_spreads: dict[int, float]
    dk1_price_ids: tuple[int, ...]
    de_price_ids: tuple[int, ...]


def _hour_profile(local_hours, values):
    # A repeated Copenhagen clock hour contributes twice to the full day's mean
    # but is averaged for the clock-hour feature. A skipped clock hour is absent.
    by_hour = {}
    for hour, value in zip(local_hours, values, strict=True):
        by_hour.setdefault(hour, []).append(value)
    return {hour: mean(samples) for hour, samples in by_hour.items()}


def known_curve(book: PriceBook, origin: datetime) -> KnownCurve | None:
    """Newest complete auction day strictly visible at issue time, up to D+1.

    Yesterday is the fallback during import delays. Older curves are considered
    stale. A backfilled revision can only enter after it was actually retrieved.
    """
    origin = utc(origin)
    today = origin.astimezone(COPENHAGEN).date()
    for day in (today + DAY, today, today - DAY):
        hours = list(hours_between(local_midnight(day), local_midnight(day + DAY)))
        dk1 = [book.hour("DK1", hour, origin, proxy=False) for hour in hours]
        if any(quote is None for quote in dk1):
            continue
        prices = [quote.eur for quote in dk1]
        local_hours = [hour.astimezone(COPENHAGEN).hour for hour in hours]
        evening_peak = max(price for hour, price in zip(local_hours, prices, strict=True) if 17 <= hour < 22)
        de = [book.hour("DE", hour, origin, proxy=False) for hour in hours]
        spreads = []
        de_ids = ()
        if all(quote is not None for quote in de):
            spreads = [price - quote.eur for price, quote in zip(prices, de, strict=True)]
            de_ids = tuple(id_ for quote in de for id_ in quote.ids)
        return KnownCurve(
            day=day,
            mean_price=mean(prices),
            hourly_prices=_hour_profile(local_hours, prices),
            evening_peak=evening_peak,
            mean_spread=mean(spreads) if spreads else None,
            hourly_spreads=_hour_profile(local_hours, spreads) if spreads else {},
            dk1_price_ids=tuple(id_ for quote in dk1 for id_ in quote.ids),
            de_price_ids=de_ids,
        )
    return None


def curve_features(curve: KnownCurve | None, target: datetime) -> dict[str, float | None]:
    """Features for subsequent delivery dates only. Missing observations stay missing."""
    local = utc(target).astimezone(COPENHAGEN)
    if curve is None or local.date() <= curve.day:
        return dict.fromkeys((*CURVE_FEATURES, *SPREAD_FEATURES))
    return {
        "known_dk1_mean_eur_mwh": curve.mean_price,
        "known_dk1_hour_eur_mwh": curve.hourly_prices.get(local.hour),
        "known_dk1_evening_peak_eur_mwh": curve.evening_peak,
        "known_curve_days_before_target": (local.date() - curve.day).days,
        "known_dk1_de_mean_spread_eur_mwh": curve.mean_spread,
        "known_dk1_de_hour_spread_eur_mwh": curve.hourly_spreads.get(local.hour),
    }
