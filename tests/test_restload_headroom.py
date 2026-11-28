from datetime import date

from ems.timebase import DAY, HOUR, local_midnight
from scripts.diagnose_restload_headroom import QUARTER, final_capacity_day, fit_is_available


def test_final_capacity_includes_four_quarters_for_every_hour_at_dst_change():
    day = date(2026, 10, 25)
    start = local_midnight(day)
    cutoff = start + 24 * HOUR
    versions = {start + index * QUARTER: [(start - DAY, 1600, 1500)] for index in range(100)}
    last = start + 99 * QUARTER
    versions[last].append((cutoff, 600, 500))

    published, (minimum_import, average_import, minimum_export, average_export) = final_capacity_day(versions, day)
    assert published == cutoff
    assert (minimum_import, average_import, minimum_export, average_export) == (600, 1590, 500, 1490)
    del versions[last]
    assert final_capacity_day(versions, day) is None


def test_refitted_models_require_both_settlement_and_last_revision_before_fold_cutoff():
    day = date(2026, 10, 25)
    target = local_midnight(day)
    settlement = target + HOUR + 21 * DAY
    revised_capacity = settlement + HOUR
    item = (day, target, (), ((120,),), True)

    assert not fit_is_available(item, settlement - QUARTER, {day: target})
    assert not fit_is_available(item, settlement, {day: revised_capacity})
    assert fit_is_available(item, revised_capacity, {day: revised_capacity})
