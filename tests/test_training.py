import numpy as np

from ems.features import PriceBook, SignalBook
from ems.sources import store_prices
from ems.timebase import DAY, HOUR, hours_between, utc
from ems.training import assess_interval_release, build_splits, calibration, fit_booster, interval, predict_split
from test_market import price


def test_chronological_fit_calibration_and_holdout(db, cfg):
    cutoff = utc("2025-05-01T00:00Z")
    first = cutoff - 140 * DAY
    rows = [price(ts, 20 + ts.hour * 2 + ts.weekday(), retrieved=cutoff, historical=True)
            for ts in hours_between(first, cutoff)]
    with db.begin() as conn:
        store_prices(conn, rows)
        book = PriceBook.load(conn, first, cutoff, cutoff, ["DK1"])
    split, _ = build_splits(cfg, book, SignalBook([]), cutoff, [])
    assert all(len(rows) >= 350 for rows in split.values())
    for before, after in (("fit", "calibration"), ("calibration", "test")):
        assert max(r[0] + r[1] * HOUR for r in split[before]) < min(r[0] for r in split[after])
    assert all(row[5] is None for rows in split.values() for row in rows)
    params = dict(objective="regression", num_threads=2, verbosity=-1)
    booster = fit_booster(split["fit"], params)
    predictions = predict_split(booster, "lightgbm", split["test"], 2)
    assert len(predictions) == len(split["test"])
    assert np.isfinite(predictions).all()
    errors = calibration(predict_split(booster, "lightgbm", split["calibration"], 2), split["calibration"])
    p10, p50, p90 = interval(float(predictions[0]), 72, errors)
    assert p10 <= p50 <= p90


def test_release_requires_independent_empirical_coverage():
    calibrator = {"bins": {"1": {"n": 200, "offsets": [-20, 0, 20]},
                           "2": {"n": 200, "offsets": [-30, 0, 30]}}}
    independent = {"by_lead_day": {"1": {"p10_p90_n": 130, "p10_p90_coverage": .82},
                                    "2": {"p10_p90_n": 140, "p10_p90_coverage": .49}}}
    report = assess_interval_release(calibrator, independent)
    assert report["1"]["released"] and not report["2"]["released"]
    assert interval(100, 24, calibrator, released_only=True) == [80, 100, 120]
    assert interval(100, 48, calibrator, released_only=True) == [None, None, None]
