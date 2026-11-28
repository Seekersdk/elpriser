import math

from ems.features import QUARTER
from ems.timebase import DAY, HOUR, hours_between, local_midnight, utc
from scripts.compare_no2_price_signals import capacity_at, reservoir_at, reservoir_versions


def test_capacity_uses_only_next_day_versions_known_at_issue_on_dst_weekend():
    origin = utc("2026-10-24T12:00Z")
    delivery = utc("2026-10-24T22:00Z")
    end = utc("2026-10-25T23:00Z")
    rows = {
        hour + offset * QUARTER: [(origin - HOUR, 700, 900)]
        for hour in hours_between(delivery, end)
        for offset in range(4)
    }
    assert len(rows) == 100
    rows[delivery].append((origin + HOUR, 1, 2))
    rows[end] = [(origin - HOUR, 3, 4)]
    assert capacity_at(rows, origin) == (700, 700, 900, 900)

    rows[delivery] = [(origin + HOUR, 1, 2)]
    assert all(math.isnan(value) for value in capacity_at(rows, origin))


def test_reservoir_snapshot_is_hidden_until_after_weekly_publication():
    rows = [
        dict(iso_aar=2020, iso_uke=46, dato_Id="2020-11-15", fyllingsgrad=.75, endring_fyllingsgrad=0),
        dict(iso_aar=2026, iso_uke=46, dato_Id="2026-11-15", fyllingsgrad=.50, endring_fyllingsgrad=-.02),
    ]
    versions = reservoir_versions(rows)
    dates = [row[0] for row in versions]
    release = utc("2026-11-18T23:00Z")
    assert release == local_midnight(utc("2026-11-15T00:00Z").date() + 4 * DAY)
    assert all(math.isnan(value) for value in reservoir_at(versions, dates, release - HOUR))
    assert reservoir_at(versions, dates, release) == (-25, -2)
