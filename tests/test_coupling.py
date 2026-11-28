from ems.coupling import (
    GermanPrediction, GermanSample, charging_regret, coupled_prediction,
    crossfit_de, de_training_examples, german_sample,
)
from ems.features import PriceBook
from ems.germany import GERMANY_FEATURES
from ems.sources import store_prices
from ems.timebase import DAY, HOUR, utc
from test_market import price


def test_german_stage_cannot_use_the_price_published_after_issuance(db):
    origin = utc("2025-05-20T13:00Z")
    target = origin + DAY
    with db.begin() as conn:
        store_prices(conn, [price(target - 7 * DAY, 40, retrieved=origin - HOUR, area="DE")])
        store_prices(conn, [price(target, 140, retrieved=origin + HOUR, area="DE")])
        book = PriceBook.load(conn, origin - 8 * DAY, target + HOUR, target + HOUR, ["DE"])
    before = german_sample(book, origin, target, [None] * len(GERMANY_FEATURES), track=True)
    after = german_sample(book, origin + HOUR, target, [None] * len(GERMANY_FEATURES), track=True)
    assert before.official is None and before.seasonal == 40
    assert after.official == 140 and after.official_ids


def test_german_fit_checks_delivery_and_publication_at_fold_cutoff(db):
    cutoff = utc("2025-05-20T13:00Z")
    earlier, delayed, undelivered = cutoff - 4 * HOUR, cutoff - 3 * HOUR, cutoff
    with db.begin() as conn:
        store_prices(conn, [
            price(earlier, 100, retrieved=cutoff - HOUR, area="DE"),
            price(delayed, 200, retrieved=cutoff + HOUR, area="DE"),
            price(undelivered, 300, retrieved=cutoff - HOUR, area="DE"),
        ])
        book = PriceBook.load(conn, cutoff - DAY, cutoff + DAY, cutoff + HOUR, ["DE"])
    samples = [GermanSample(cutoff - DAY, target, (), 20) for target in (earlier, delayed, undelivered)]
    examples = de_training_examples(book, samples, cutoff, proxy=True)
    assert examples == [(samples[0], 80)]


def test_crossfit_uses_first_issue_of_each_block(monkeypatch):
    first = utc("2025-05-20T12:00Z")
    origins = [first, first + DAY, first + 28 * DAY, first + 30 * DAY]
    samples = [GermanSample(origin, origin + HOUR, (5,), 10) for origin in origins]
    fitted = []

    class Booster:
        def __init__(self, residual):
            self.residual = residual

        def predict(self, values, num_threads):
            return [self.residual] * len(values)

    def fit(_, samples_, cutoff, proxy, params):
        assert samples_ is samples
        fitted.append(cutoff)
        return Booster(len(fitted))

    monkeypatch.setattr("ems.coupling.fit_de_stage", fit)
    forecasts, cutoffs = crossfit_de(None, samples, True, {}, 1)
    assert cutoffs == [origins[0], origins[2]]
    assert fitted == cutoffs
    assert [quote.value for quote in forecasts] == [11, 11, 12, 12]


def test_coupled_forecast_accepts_zero_and_falls_back_for_missing_inputs():
    class Booster:
        def predict(self, values, num_threads):
            assert values.tolist() == [[1, 0]]
            return [5]

    de = [GermanPrediction(0, "official", ()), GermanPrediction(40, "forecast", ()),
          GermanPrediction(None, "missing", ())]
    values = coupled_prediction(Booster(), [[1], [2], [3]], [30, 35, 40], [True, False, True], de,
                                [33, 38, 43], 1)
    assert values.tolist() == [35, 38, 43]


def test_charging_regret_counts_realized_cost_of_two_consecutive_hours():
    origin = utc("2025-05-20T12:00Z")
    rows = [(origin, lead, None, actual, None, None)
            for lead, actual in ((1, 20), (2, 20), (4, 40), (5, 60))]
    assert charging_regret([30, 30, 5, 5], rows) == {"origins": 1, "mean_regret_eur_mwh": 30}
    assert charging_regret([30, 30, 5, 5], rows, horizon_hours=4) == {"origins": 1, "mean_regret_eur_mwh": 0}
