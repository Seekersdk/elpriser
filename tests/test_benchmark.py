from ems.baselines import hybrid_prediction, recent_days
from ems.benchmark import compare_baselines, summarise
from ems.features import PriceBook
from ems.sources import store_prices
from ems.timebase import DAY, HOUR, hours_between, local_midnight, utc
from test_market import price


def test_recent_price_profile_excludes_late_revisions_and_incomplete_days(db):
    origin = utc("2025-05-10T12:00Z")
    complete = local_midnight(origin.date() - 2 * DAY)
    previous = local_midnight(origin.date() - DAY)
    with db.begin() as conn:
        rows = [price(ts, 40, retrieved=origin - HOUR) for ts in hours_between(complete, previous)]
        rows.extend(price(ts, 150, retrieved=origin + HOUR if ts == previous else origin - HOUR)
                    for ts in hours_between(previous, previous + DAY))
        store_prices(conn, rows)
        store_prices(conn, [price(complete, 500, retrieved=origin + HOUR)])
        book = PriceBook.load(conn, complete, origin, origin + 2 * HOUR, ["DK1"])
    profile = recent_days(book, origin)
    assert [row.level for row in profile] == [40]
    assert len(profile[0].price_ids) == 24


def test_hybrid_preserves_short_horizon_and_moves_towards_recent_profile():
    issued = utc("2025-05-10T12:00Z")
    assert hybrid_prediction(100, 80, issued, issued + 72 * HOUR) == 100
    assert hybrid_prediction(100, 80, issued, issued + 96 * HOUR) == 90
    assert hybrid_prediction(100, 80, issued, issued + 120 * HOUR) == 80


def test_benchmark_keeps_empty_data_explicit(db, cfg):
    result = compare_baselines(db, cfg, [utc("2025-06-01T00:00Z")])
    assert result["state"] == "insufficient_data"
    assert result["combined"]["baseline"]["mae"] is None
    assert summarise([])["baseline-hybrid"]["daily"]["cheapest_hit_rate"] is None
