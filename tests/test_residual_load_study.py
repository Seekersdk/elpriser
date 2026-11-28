from contextlib import nullcontext
from datetime import date
from pathlib import Path

import numpy as np

from ems.timebase import DAY, HOUR, utc
from scripts.compare_residual_load import (
    CONTROL_FEATURES, FIRST_STAGE, FOLDS, component_labels, component_scores, crossfit_targets, gas_at, gas_series,
    german_hourly, load_component_inputs, residual_load,
)


def test_component_fit_excludes_late_delivery_and_later_weather():
    cutoff = utc("2026-07-01T12:00Z")
    delay = 2 * DAY
    ready = cutoff - delay - HOUR
    late = ready + HOUR

    def sample(target, issue, supported=True):
        return issue.date(), target, (issue,), (), supported

    rows = [sample(ready, cutoff - 7 * DAY), sample(late, cutoff - 7 * DAY),
            sample(ready, cutoff), sample(ready, cutoff - 7 * DAY, False)]
    observations = {ready: (100, 80, 5), late: (100, 60, 30)}

    assert component_labels(rows, observations, cutoff, delay) == [0]


def test_german_quarter_hours_average_power_and_require_a_complete_hour():
    def quarter(minute, value):
        return {"timestamp": f"2026-07-01T12:{minute:02}:00Z",
                "values": {"load": value, "wind_onshore": 6, "wind_offshore": 2, "solar": 4}}

    payload = {"unit": "MW", "interval_minutes": 15,
               "data": [quarter(0, 8), quarter(15, 10), quarter(30, 12), quarter(45, 14)]}
    assert german_hourly(payload) == {"2026-07-01T12:00:00+00:00": [11, 8, 4]}
    payload["data"].pop()
    assert german_hourly(payload) == {}


def test_residual_load_can_be_negative():
    assert residual_load(np.array([[10, 8, 4], [10, 3, 2]])).tolist() == [-2, 5]


def test_direct_restload_predictions_preserve_negative_values(monkeypatch):
    current = utc(f"{FIRST_STAGE}T12:00Z")
    training_hours = [current - i * DAY for i in range(16, 2, -1)]
    observed = {target: (-600,) for target in training_hours}
    features = [0.0] * len(CONTROL_FEATURES)
    samples = [((target - DAY).date(), target, (target - DAY, 24, features), (), True)
               for target in training_hours]
    samples.append((current.date(), current + DAY, (current, 24, features), (), True))

    class Booster:
        def predict(self, matrix, num_threads):
            return np.full(len(matrix), -550.0)

    monkeypatch.setattr("scripts.compare_residual_load.lgb.train", lambda *args, **kwargs: Booster())
    predictions, _, _ = crossfit_targets(samples, "DE", observed)
    clipped, _, _ = crossfit_targets(samples, "DE", observed, clip_nonnegative=True)
    assert predictions[-1, 0] == -550
    assert clipped[-1, 0] == 0


def test_gas_uses_metadata_exchange_units_and_excludes_the_latest_unreleased_days():
    rows = [
        {"GasDay": day, "THEPriceDKK_kWh": price, "ExchangeRateEUR_DKK": 750}
        for day, price in (("2026-07-01", .15), ("2026-07-08", .30), ("2026-07-09", .90))
    ]
    prices = gas_series(rows)
    assert gas_at(utc("2026-07-10T12:00Z"), prices, sorted(prices)) == (40, 20)
    latest, _ = gas_at(utc("2026-07-10T22:00Z"), prices, sorted(prices))
    assert latest == 120


def test_restload_diagnostics_use_a_threshold_from_before_the_test_period():
    first = FOLDS[0]
    hour = utc("2026-07-06T12:00Z")
    past = [(first - DAY, hour - DAY, (None, 1), (), True)] * 100
    test = [(first, hour + index * HOUR, (None, index + 1), (), True) for index in range(4)]
    forecasts = np.asarray([(30, 10, 0)] * 100 + [(30, 0, 0), (30, 0, 0), (30, 20, 0), (30, 20, 0)])
    observed = {hour + index * HOUR: (30, wind, 0) for index, wind in enumerate((0, 20, 0, 20))}

    report = component_scores([*past, *test], observed, forecasts, forecasts)

    assert report["high_restload"]["threshold_mw"] == 20
    assert report["high_restload"]["recall"] == .5
    assert report["high_restload"]["precision"] == .5
    assert report["mae_by_forecast_day"]["1"]["restload_mw"] == 10


def test_price_book_includes_published_delivery_hours_after_the_scoring_clock(monkeypatch):
    module = "scripts.compare_residual_load"
    cutoff = utc("2026-11-23T10:00Z")
    seen = []

    class Engine:
        def connect(self):
            return nullcontext(object())

    def load_prices(conn, start, end, as_of, areas):
        seen.append((end, as_of))
        return object()

    monkeypatch.setattr(f"{module}.Settings", object)
    monkeypatch.setattr(f"{module}.engine_for", lambda settings: Engine())
    monkeypatch.setattr(f"{module}.utcnow", lambda: cutoff)
    monkeypatch.setattr(f"{module}.read_json", lambda path: {"series": {"DK1": {}, "DE": {}}, "retrieved_at": cutoff})
    monkeypatch.setattr(f"{module}.PriceBook.load", load_prices)
    monkeypatch.setattr(f"{module}.SignalBook.load", lambda *args, **kwargs: object())
    monkeypatch.setattr(f"{module}.read_market", lambda *args, **kwargs: [])

    load_component_inputs(Path("unused"), last_issue=date(2026, 11, 15))

    assert seen == [(utc("2026-11-23T23:00Z"), cutoff)]
