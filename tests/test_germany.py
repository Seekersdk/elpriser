from datetime import date
from types import SimpleNamespace

from ems.features import FEATURE_NAMES, PriceBook, SignalBook, WEATHER
from ems.germany import (
    GERMANY_FEATURES, GERMANY_RAW_TEMPERATURE_FEATURES, THERMAL_FEATURES,
    germany_prediction, germany_row, thermal_degree_hours,
)
from ems.market_calendar import CALENDAR_FEATURES, calendar_features, holidays
from ems.schema import signals
from ems.sources import WEATHER_AREAS, german_grid_load, german_industry, signal, weather
from ems.timebase import DAY, HOUR, utc
from ems.weather_time import INTERVAL_SUFFIX


def test_german_and_danish_holidays_and_bridge_days():
    assert date(2026, 10, 3) in holidays(2026)[0]
    assert date(2026, 10, 31) in holidays(2026)[1]
    assert date(2026, 6, 4) in holidays(2026)[2]
    assert date(2023, 5, 5) in holidays(2023)[3]
    assert date(2024, 4, 26) not in holidays(2024)[3]
    friday = dict(zip(CALENDAR_FEATURES, calendar_features(utc("2026-06-05T12:00Z")), strict=True))
    assert friday["de_possible_bridge_day"] == 1 and friday["de_weekend"] == 0
    saturday = dict(zip(CALENDAR_FEATURES, calendar_features(utc("2026-06-05T22:15Z")), strict=True))
    assert saturday["de_weekend"] == 1 and saturday["de_possible_bridge_day"] == 0


def test_archived_weather_is_as_of_in_all_three_zones(db):
    origin = utc("2026-11-02T12:00Z")
    target = origin + 2 * DAY
    rows = [signal("open-meteo", name, area, "forecast", "test", target, target + HOUR,
                   number, origin + 5 * DAY, issued=origin - 9 * HOUR, available=origin - HOUR,
                   basis="run_plus_8h", version="wx-old" + INTERVAL_SUFFIX)
            for (area, number) in zip(WEATHER_AREAS, (10, 11, 12), strict=True) for name in WEATHER]
    rows.extend([
        signal("open-meteo", "wind_speed_100m", "DE_NORTH", "forecast", "test", target, target + HOUR,
               70, origin + 2 * HOUR, version="later"),
        signal("open-meteo:reanalysis", "wind_speed_100m", "DE_NORTH", "observation", "test",
               target, target + HOUR, 90, target + HOUR, version="observed"),
        signal("smard:410", "load_mw", "DE", "observation", "MW", origin - 2 * HOUR, origin - HOUR,
               55_000, origin + HOUR),
    ])
    with db.begin() as conn:
        conn.execute(signals.insert(), rows)
        book = SignalBook.load(conn, origin - DAY, target + 2 * DAY, origin + 6 * DAY, training=True)
    values, supported, _ = germany_row(PriceBook([]), book, origin, target, [None] * len(FEATURE_NAMES))
    features = dict(zip(GERMANY_FEATURES, values, strict=True))
    assert supported and features["de_north_wind_speed_100m"] == 11
    assert features["de_ruhr_shortwave_radiation"] == 12
    assert features["de_ruhr_heating_degree_hours"] == 6
    assert features["de_ruhr_cooling_degree_hours"] == 0
    assert features["de_recent_load_mw"] is None
    assert "neighbor_previous_week_DE" in features
    assert not any(field.endswith(("_DK2", "_SE3", "_SE4")) for field in features)


def test_weather_falls_back_when_no_time_correct_forecast_is_available():
    assert germany_prediction(None, [[10], [20]], [65, 75], [False, False], 1).tolist() == [65, 75]


def test_temperature_splits_heat_and_cooling_without_inventing_missed_data():
    assert thermal_degree_hours(5) == (13, 0)
    assert thermal_degree_hours(29) == (0, 7)
    assert thermal_degree_hours(18) == thermal_degree_hours(20) == thermal_degree_hours(22) == (0, 0)
    assert thermal_degree_hours(None) == (None, None)


def test_preexisting_weather_booster_receives_only_its_original_features():
    class OldBooster:
        def feature_name(self):
            return list(GERMANY_RAW_TEMPERATURE_FEATURES)

        def predict(self, values, *, num_threads):
            assert values.shape == (1, len(GERMANY_RAW_TEMPERATURE_FEATURES))
            assert values[0, -1] == len(GERMANY_RAW_TEMPERATURE_FEATURES) - 1
            return [2.0]

    assert len(THERMAL_FEATURES) == 6
    values = [list(range(len(GERMANY_FEATURES)))]
    assert germany_prediction(OldBooster(), values, [65], [True], 1).tolist() == [67]


def test_weather_multi_location_archive_keeps_location_and_vintage(cfg):
    run = utc("2026-10-10T00:00Z")

    class HTTP:
        def get(self, url, *, params):
            assert url == cfg.weather_archive_url
            assert len(params["latitude"].split(",")) == 3
            return SimpleNamespace(json=lambda: [
                {"hourly": {"time": ["2026-10-11T10:00"], "temperature_2m": [value]}}
                for value in (10, 11, 12)
            ])

    data = weather(HTTP(), cfg, run=run)
    temp = [row for row in data if row["name"] == "temperature_2m"]
    assert [(row["area"], row["value"]) for row in temp] == [("DK1", 10), ("DE_NORTH", 11), ("DE_RUHR", 12)]
    assert all(row["available_at"] == run + 8 * HOUR and row["published_at"] is None for row in temp)


def test_smard_quarter_energy_to_power_and_industry_vintage():
    start = utc("2026-10-19T00:00Z")
    timestamp = int(start.timestamp() * 1000)

    class HTTP:
        def get(self, url, **kwargs):
            if url.endswith("index_quarterhour.json"):
                payload = {"timestamps": [timestamp]}
            elif "smard.de" in url:
                payload = {"series": [[timestamp, 10_000]], "meta_data": {"created": timestamp}}
            else:
                payload = {"id": ["geo", "time"], "size": [1, 1],
                           "dimension": {"time": {"category": {"index": {"2026-08": 0}}}},
                           "updated": "2026-10-10T00:00Z", "value": {"0": 90.1}}
            return SimpleNamespace(json=lambda: payload)

    load, = german_grid_load(HTTP(), start, start + HOUR, forecast=True)
    industry, = german_industry(HTTP())
    assert load["kind"] == "forecast" and load["value"] == 40_000
    assert load["published_at"] is None and load["retrieved_at"] == load["available_at"]
    assert industry["value"] == 90.1 and industry["start"] == utc("2026-08-01T00:00Z")
    assert industry["end"] == utc("2026-09-01T00:00Z")
    assert industry["retrieved_at"] == industry["available_at"] and industry["published_at"] is None
