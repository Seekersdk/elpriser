from math import isfinite
from statistics import mean

import numpy as np

from .features import FEATURE_NAMES, WEATHER
from .market_calendar import CALENDAR_FEATURES, calendar_features
from .sources import WEATHER_AREAS
from .timebase import HOUR, floor_hour

GERMANY_MODEL = "lightgbm-de-weather"
PRICE_AND_GRID_FIELDS = tuple(
    name for name in FEATURE_NAMES
    if name not in (*WEATHER, "reservoir_fill") and (
        not name.startswith("neighbor_") or name == "neighbor_previous_week_DE"
    )
)
BASE_FIELDS = tuple(FEATURE_NAMES.index(name) for name in PRICE_AND_GRID_FIELDS)
GERMAN_SIGNALS = ("de_load_forecast_mw", "de_recent_load_mw", "de_industry_output_index")
RAW_WEATHER_FEATURES = tuple(f"{area.lower()}_{name}" for area in WEATHER_AREAS for name in WEATHER)
HEATING_BASE_C = 18.0
COOLING_BASE_C = 22.0
TEMPERATURE_FIELDS = tuple(RAW_WEATHER_FEATURES.index(f"{area.lower()}_temperature_2m") for area in WEATHER_AREAS)
THERMAL_FEATURES = tuple(
    f"{area.lower()}_{demand}_degree_hours" for area in WEATHER_AREAS for demand in ("heating", "cooling")
)
GERMANY_RAW_TEMPERATURE_FEATURES = (
    *PRICE_AND_GRID_FIELDS, "de_previous_day_price", "de_recent_price",
    *CALENDAR_FEATURES, *GERMAN_SIGNALS, *RAW_WEATHER_FEATURES,
)
GERMANY_FEATURES = (*GERMANY_RAW_TEMPERATURE_FEATURES, *THERMAL_FEATURES)
GERMANY_FEATURE_INDEX = {name: index for index, name in enumerate(GERMANY_FEATURES)}
WEATHER_OFFSET = len(GERMANY_RAW_TEMPERATURE_FEATURES) - len(RAW_WEATHER_FEATURES)
REQUIRED_WEATHER = ("temperature_2m", "wind_speed_100m", "shortwave_radiation")
REQUIRED_WEATHER_FIELDS = tuple(
    RAW_WEATHER_FEATURES.index(f"{area.lower()}_{name}") for area in WEATHER_AREAS for name in REQUIRED_WEATHER
)
MIN_FIT_ORIGINS = 14
MIN_TEST_ORIGINS = 7


def thermal_degree_hours(temperature):
    if temperature is None:
        return None, None
    return max(0.0, HEATING_BASE_C - temperature), max(0.0, temperature - COOLING_BASE_C)


def germany_row(book, signals, origin, target, legacy_values, proxy=False, *, track=False):
    origin_hour = floor_hour(origin)
    price_rows = [book.hour("DE", origin_hour - k * HOUR, origin, proxy) for k in (24, 1)]
    load_target = signals.forecast("load_mw", origin, target, area="DE")
    # An observed hour contributes only after that delivery hour has ended and its records were ingested.
    load_recent = signals.forecast("load_mw", origin, origin_hour - 2 * HOUR, area="DE", kind="observation")
    industry = signals.indicator("de_industry_output_index", "DE", origin, 150)
    industry_rows = (industry,) if industry else ()
    weather_rows = [signals.forecast(name, origin, target, area=area)
                    for area in WEATHER_AREAS for name in WEATHER]

    def signal_mean(rows):
        return mean(row["value"] for row in rows) if rows and all(row["value"] is not None for row in rows) else None

    weather_values = [signal_mean(rows) for rows in weather_rows]
    values = [
        *(legacy_values[index] for index in BASE_FIELDS),
        *(row.eur if row else None for row in price_rows),
        *calendar_features(target),
        *(signal_mean(rows) for rows in (load_target, load_recent, industry_rows)),
        *weather_values,
        *(degree_hours for index in TEMPERATURE_FIELDS
          for degree_hours in thermal_degree_hours(weather_values[index])),
    ]
    supported = all(weather_values[index] is not None for index in REQUIRED_WEATHER_FIELDS)
    if not track:
        return values, supported, {}
    rows = (*load_target, *load_recent, *industry_rows, *(row for group in weather_rows for row in group))
    return values, supported, {
        "prices": sorted({ident for row in price_rows if row for ident in row.ids}),
        "signals": sorted({row["id"] for row in rows}),
        "availability": sorted({row["availability_basis"] for row in rows if row["availability_basis"] != "first_seen"}),
    }


def germany_prediction(booster, values, baseline, weather_supported, threads, *, without_weather=False):
    residuals = np.zeros(len(values))
    indexes = [index for index, (price, has_weather) in enumerate(zip(baseline, weather_supported, strict=True))
               if price is not None and isfinite(price) and has_weather]
    if indexes:
        matrix = np.asarray([values[index] for index in indexes], dtype=float)
        if without_weather:
            matrix[:, WEATHER_OFFSET:] = np.nan
        # Keep saved models with the original raw-temperature schema usable across a software upgrade.
        fields = tuple(booster.feature_name())
        if fields != GERMANY_FEATURES:
            matrix = matrix[:, [GERMANY_FEATURE_INDEX[name] for name in fields]]
        residuals[indexes] = booster.predict(matrix, num_threads=threads)
    return np.asarray(baseline, dtype=float) + residuals
