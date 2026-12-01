from collections import Counter
from datetime import date

import numpy as np

from ems.features import PriceBook, SignalBook
from ems.germany import GERMANY_FEATURES, MIN_FIT_ORIGINS, MIN_TEST_ORIGINS
from ems.known_curve import CURVE_FEATURES, SPREAD_FEATURES
from ems.schema import models, runs, signals
from ems.sources import WEATHER_AREAS, signal
from ems.timebase import DAY, HOUR, hours_between, local_midnight
from ems.weather_time import DELIVERY_HOUR, INTERVAL_SUFFIX, SOURCE_HOUR
from ems.weather_curve_study import Sample, collect, day_scores, eligible_days, evaluate, issue_signals, replay


def quote(i, ts, value, seen, minutes=60):
    return dict(id=i, area="DK1", start=ts, end=ts + minutes * HOUR / 60, resolution_minutes=minutes,
                eur_mwh=value, dkk_mwh=None, retrieved_at=seen, available_at=seen, availability_basis="first_seen")


def test_training_uses_label_revision_known_before_split_and_excludes_partial_known_days():
    anchor = local_midnight(date(2026, 10, 25))
    origin, split = anchor - DAY, anchor + 3 * DAY
    data = [quote(i, t, 3, anchor) for i, t in enumerate(hours_between(anchor, anchor + 7 * DAY))]
    data.extend([quote(200, anchor, 700, split + DAY),  # revision after training cutoff
                 quote(201, anchor + 26 * HOUR + HOUR / 4, -5, origin, minutes=15)])
    excluded = Counter()
    days = dict(eligible_days(PriceBook(data), origin, anchor, split, True, excluded))
    assert len(days[1]) == 25 and days[1][0][1] == 3
    assert set(days) == {1}
    assert excluded["already_official_or_partial_price"] == 1
    assert excluded["overlaps_holdout"] == 4 and excluded["partial_horizon_day"] == 1


def test_delayed_actual_is_not_yet_scoreable():
    anchor = local_midnight(date(2026, 3, 29))
    origin = anchor - DAY
    data = [quote(i, t, 7, anchor) for i, t in enumerate(hours_between(anchor, anchor + 23 * HOUR))]
    data[-1]["retrieved_at"] = anchor + DAY
    assert not list(eligible_days(PriceBook(data), origin, anchor, anchor, False, Counter()))
    scored = dict(eligible_days(PriceBook(data), origin, anchor, anchor + DAY, False, Counter()))
    assert len(scored[1]) == 23


def test_replay_reads_observed_inputs_at_real_issue_and_retrains_on_delivery_hour(db):
    anchor = local_midnight(date(2026, 4, 6))
    origin = anchor - 12 * HOUR
    data = [quote(i, t, 80., anchor) for i, t in enumerate(hours_between(anchor, anchor + DAY))]
    data += [quote(100 + i, t - 7 * DAY, 10., origin - 3 * DAY)
             for i, t in enumerate(hours_between(anchor, anchor + DAY))]
    book = PriceBook(data)

    def forecast(seen, version):
        return [
            signal("open-meteo", name, area, "forecast", "test", anchor + i * HOUR,
                   anchor + (i + 1) * HOUR, i + 1., seen, issued=origin - 10 * HOUR,
                   available=origin - 2 * HOUR, basis="run_plus_8h", version=version)
            for name in ("temperature_2m", "wind_speed_100m", "shortwave_radiation")
            for area in WEATHER_AREAS for i in range(25)
        ]

    with db.begin() as conn:
        conn.execute(signals.insert(), forecast(origin + HOUR, "late-run"))
        args = conn, book, [(origin, anchor, "test")], origin - HOUR, anchor + DAY
        samples, reasons = collect(*args)
        assert not samples["holdout"] and reasons["holdout"]["incomplete_baseline_or_paired_weather"] == 1
        conn.execute(signals.insert(), forecast(origin - HOUR, "seen-run"))
        samples, _ = collect(*args)
    assert len(samples["holdout"]) == 24
    row = samples["holdout"][0]
    sun = GERMANY_FEATURES.index("dk1_shortwave_radiation")
    assert row.weather[SOURCE_HOUR][sun] == 1 and row.weather[DELIVERY_HOUR][sun] == 2


def test_compact_signal_query_matches_full_book_for_both_views_and_native_grid_intervals(db):
    start = local_midnight(date(2026, 8, 3))
    origin, end = start - 8 * HOUR, start + 2 * HOUR
    records = []
    for field in ("shortwave_radiation", "precipitation", "temperature_2m"):
        for offset in range(-2, 4):
            hour = start + offset * HOUR
            for i, (source, version, delay) in enumerate((
                ("open-meteo", "old1", 6), ("open-meteo", "old2", 4),
                ("open-meteo", "new1" + INTERVAL_SUFFIX, 5),
                ("open-meteo", "new2" + INTERVAL_SUFFIX, 4), ("other", "native", 7),
            )):
                records.append(signal(source, field, "DK1", "forecast", "test", hour, hour + HOUR,
                                      10 * offset + i, origin - delay * HOUR, version=version))
    records.append(signal("open-meteo", "shortwave_radiation", "DK1", "forecast", "test", start, start + HOUR,
                          None, origin, version="missing-latest"))
    de_load = origin - 2 * HOUR
    for name, area, kind, stamp in (("load_mw", "DE", "observation", de_load),
                                    ("load_mw", "DE", "forecast", start),
                                    ("onshore_wind_mw", "DK1", "forecast", start)):
        for q in range(4):
            hour = stamp + q * HOUR / 4
            records.extend(signal("grid", name, area, kind, "MW", hour, hour + HOUR / 4, q + i,
                                  origin - (3 - i) * HOUR, version=f"g{i}") for i in range(3))
    midnight = origin.replace(hour=0)
    for age in (8, 28, 35):
        for name, zone in (("de_industry_output_index", "DE"), ("ttf_front_eur_mwh", "EU")):
            stamp = midnight - age * DAY
            records.append(signal("index", name, zone, "indicator", "test", stamp, stamp + DAY,
                                  age, origin - 3 * HOUR, version=f"i{age}"))
    with db.begin() as conn:
        conn.execute(signals.insert(), records)
        compact = issue_signals(conn, origin, start, end)
        full = SignalBook.load(conn, origin - 30 * DAY, end + HOUR, origin)
    assert len(compact.ids) < len(full.ids) / 2
    for mode in (SOURCE_HOUR, DELIVERY_HOUR):
        left, right = compact.with_weather_alignment(mode), full.with_weather_alignment(mode)
        for hour in hours_between(start, end):
            for name in ("shortwave_radiation", "precipitation", "temperature_2m", "onshore_wind_mw"):
                assert [r["id"] for r in left.forecast(name, origin, hour)] == [
                    r["id"] for r in right.forecast(name, origin, hour)]
        for stamp, kind in ((start, "forecast"), (de_load, "observation")):
            result = left.forecast("load_mw", origin, stamp, area="DE", kind=kind)
            assert len(result) == 4 and [r["id"] for r in result] == [
                r["id"] for r in right.forecast("load_mw", origin, stamp, area="DE", kind=kind)]
        for name, zone, limit in (("de_industry_output_index", "DE", 150), ("ttf_front_eur_mwh", "EU", 10)):
            assert left.indicator(name, zone, origin, limit)["id"] == right.indicator(name, zone, origin, limit)["id"]


def test_battery_scores_charge_before_discharge_and_counts_idle():
    start = local_midnight(date(2026, 3, 29))
    actual = [10., 10., 40., 40., *([15.] * 19)]
    rows = [Sample(start - DAY, start + i * HOUR, 1, p, 0., {}, {}) for i, p in enumerate(actual)]
    perfect = day_scores(actual, rows, 7.5)
    assert perfect["1"] == {"hours": 23, "cycles": 1, "mae_oere_kwh": 0., "missed_spread_oere_kwh": 0.}
    idle = day_scores(np.zeros(23), rows, 7.5)
    assert idle["1"]["missed_spread_oere_kwh"] == 22.5
    assert idle["7"]["missed_spread_oere_kwh"] is None


def test_sparse_real_issuance_selection_keeps_first_and_no_scores(db):
    first = local_midnight(date(2026, 11, 1))
    with db.begin() as conn:
        conn.execute(models.insert().values(version="baseline", model_id="baseline", created_at=first,
                                            artifact=None, parameters={}, evaluation={}))
        for i, hours in enumerate([2, 4, 26]):
            issue = first + hours * HOUR
            conn.execute(runs.insert().values(id=str(i), cycle_id=str(i), model_version="baseline",
                                              area="DK1", created_at=issue, start=issue, end=issue + 8 * DAY,
                                              anchor=issue + DAY, resolution_minutes=60, is_champion=True,
                                              inputs={}, summary={}))
        report = replay(conn, date(2026, 11, 2), 14, 7, first + 30 * HOUR, 7.5, 1)
    assert [r["cycle_id"] for r in report["issuances"]] == ["0", "2"]
    assert report["state"] == "insufficient_archive"
    assert report["archived_origin_days"] == {"fit": 1, "holdout": 1}
    assert report["coverage_state"] == "not_evaluated" and report["paired_samples"] is None
    assert all(v["state"] == "insufficient_archive" for v in report["variants"].values())


def test_lightgbm_comparison_uses_common_rows_and_withholds_absent_spread():
    base = local_midnight(date(2026, 4, 1))
    samples = {"fit": [], "holdout": []}
    for day in range(MIN_FIT_ORIGINS + MIN_TEST_ORIGINS):
        origin = base + day * DAY
        part = "fit" if day < MIN_FIT_ORIGINS else "holdout"
        for hour in range(24):
            weather = {mode: [float(hour)] * len(GERMANY_FEATURES) for mode in (SOURCE_HOUR, DELIVERY_HOUR)}
            curve = {**dict.fromkeys(CURVE_FEATURES, 5.), **dict.fromkeys(SPREAD_FEATURES)}
            samples[part].append(Sample(origin, origin + DAY + hour * HOUR, 1, hour * .1, 0., weather, curve))
    variants = evaluate(samples, 7.5, 1)
    assert variants["known_dk1_curve_and_de_spread"]["state"] == "insufficient_archive"
    for candidate in ("control", "known_dk1_curve", "corrected_weather"):
        assert variants[candidate]["day_scores"]["1"]["hours"] == MIN_TEST_ORIGINS * 24
    assert variants["control"]["day_scores"] == variants["corrected_weather"]["day_scores"]
