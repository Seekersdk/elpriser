from datetime import date, timedelta
from statistics import mean

import pytest

from ems.features import PriceBook
from ems.known_curve import CURVE_FEATURES, SPREAD_FEATURES, curve_features, known_curve
from ems.timebase import DAY, HOUR, hours_between, local_midnight, utc


def delivery_rows(day, seen, area="DK1", minutes=60, offset=0):
    rows = []
    start = local_midnight(day)
    for i, hour in enumerate(hours_between(start, local_midnight(day + DAY))):
        for quarter in range(60 // minutes):
            time = hour + timedelta(minutes=quarter * minutes)
            rows.append(dict(start=time, end=time + timedelta(minutes=minutes), area=area,
                             retrieved_at=seen, available_at=seen, availability_basis="first_seen",
                             resolution_minutes=minutes, eur_mwh=offset + i + quarter, dkk_mwh=None))
    return rows


def book(rows):
    return PriceBook(dict(row, id=i) for i, row in enumerate(rows, start=1))


def test_tomorrows_auction_and_spread_use_only_visible_revisions():
    origin = utc("2026-12-01T14:00Z")
    day = date(2026, 12, 2)
    seen = origin - HOUR
    dk1 = delivery_rows(day, seen, minutes=15)
    de = delivery_rows(day, seen, area="DE", offset=-100)
    revised = dict(dk1[-1], eur_mwh=1000, available_at=origin + HOUR, retrieved_at=origin + HOUR)
    archive = book(dk1 + de + [revised])
    curve = known_curve(archive, origin)
    assert curve.day == day
    assert len(curve.dk1_price_ids) == 96
    assert len(curve.de_price_ids) == 24
    assert len(dk1 + de) + 1 not in curve.dk1_price_ids
    assert all(value is None for value in curve_features(curve, local_midnight(day)).values())
    target = local_midnight(day + DAY) + 18 * HOUR
    assert curve_features(curve, target) == dict(zip(
        (*CURVE_FEATURES, *SPREAD_FEATURES), (13, 19.5, 22.5, 1, 101.5, 101.5), strict=True))
    assert known_curve(archive, origin + HOUR).mean_price > curve.mean_price


def test_incomplete_or_late_backfilled_day_and_unpaired_german_curve():
    origin = utc("2026-12-01T14:00Z")
    today = date(2026, 12, 1)
    dk1 = delivery_rows(today, origin)
    de = delivery_rows(today, origin, area="DE", minutes=15)
    tomorrow = delivery_rows(today + DAY, origin, minutes=15)
    # One quarter is only retrieved by a later backfill. The proxy timestamp
    # alone must never make that day's curve visible at the original issuance.
    tomorrow[-1].update(retrieved_at=origin + 5 * DAY, availability_basis="settled_proxy")
    curve = known_curve(book(dk1 + de[:-1] + tomorrow), origin)
    assert curve.day == today
    values = curve_features(curve, local_midnight(today + DAY))
    assert values[CURVE_FEATURES[0]] == 11.5
    assert all(values[key] is None for key in SPREAD_FEATURES)
    assert curve.de_price_ids == ()
    assert known_curve(book(tomorrow), origin) is None
    assert known_curve(book(delivery_rows(today - 2 * DAY, origin)), origin) is None


@pytest.mark.parametrize(("day", "hours", "hour_two"), [
    (date(2026, 3, 29), 23, None),
    (date(2026, 10, 25), 25, 2.5),
])
def test_profile_uses_copenhagen_delivery_day_including_clock_changes(day, hours, hour_two):
    origin = local_midnight(day) - 8 * HOUR
    curve = known_curve(book(delivery_rows(day, origin)), origin)
    assert len(curve.dk1_price_ids) == hours
    assert curve.mean_price == mean(range(hours))
    next_day_at_two = local_midnight(day + DAY) + 2 * HOUR
    assert curve_features(curve, next_day_at_two)["known_dk1_hour_eur_mwh"] == hour_two
