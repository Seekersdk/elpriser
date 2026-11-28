import math

from ems.timebase import DAY, HOUR, utc
from scripts.compare_load_signals import load_profile, recent_load


def test_same_hour_load_requires_delivery_and_availability_before_origin():
    origin = utc("2026-08-03T12:00Z")
    delay = 2 * DAY
    target = origin + 5 * DAY - HOUR
    latest_visible = target - 7 * DAY
    rows = {latest_visible: 200, latest_visible - 7 * DAY: 100, target: 10_000}

    assert load_profile(rows, origin, target, delay) == 150
    assert load_profile(rows, origin - HOUR, target, delay) == 100


def test_recent_load_uses_only_elapsed_periods_after_delay():
    origin = utc("2026-08-03T12:00Z")
    delay = 21 * DAY
    cutoff = origin - delay
    rows = {cutoff - i * HOUR: 200 if i <= 168 else 100 for i in range(1, 337)}
    rows[cutoff] = 10_000
    rows[origin] = 10_000

    assert recent_load(rows, origin, delay) == (200, 100)
    assert all(math.isnan(value) for value in recent_load({}, origin, delay))
