from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import mean, median

import lightgbm as lgb
import numpy as np

from .features import local_lag
from .germany import GERMANY_FEATURES, GERMANY_FEATURE_INDEX
from .timebase import COPENHAGEN, DAY, HOUR, floor_hour

COUPLED_MODEL = "lightgbm-de-coupled"
COUPLED_FEATURES = (*GERMANY_FEATURES, "de_lu_price_at_issue")
DE_STAGE_FIELDS = tuple(
    field for field in GERMANY_FEATURES
    if field in ("hour", "weekday", "month", "lead", "ttf_front_eur_mwh", "eua_eur_t")
    or field.startswith("de_") and field != "de_lu_price_at_issue"
)
DE_STAGE_INDEX = tuple(GERMANY_FEATURE_INDEX[field] for field in DE_STAGE_FIELDS)
DE_FEATURES = (*DE_STAGE_FIELDS, "de_seasonal_level", *(f"de_lag_week_{week}" for week in range(1, 5)))
DE_WINDOW_DAYS = 180
DE_REFIT_DAYS = 28
DE_BOOST_ROUNDS = 100


@dataclass(frozen=True)
class GermanSample:
    origin: datetime
    target: datetime
    values: tuple
    seasonal: float | None
    historic_ids: tuple[int, ...] = ()
    official: float | None = None
    official_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class GermanPrediction:
    value: float | None
    status: str
    price_ids: tuple[int, ...]


def german_sample(book, origin, target, german_values, proxy=False, *, track=False):
    known = book.hour("DE", target, origin)
    cutoff_hour = floor_hour(origin)
    reference_hours = [local_lag(target, week * 7) for week in range(1, 5)]
    similar = [book.hour("DE", hour, origin, proxy) if hour < cutoff_hour else None
               for hour in reference_hours]
    references = [quote for quote in similar if quote is not None]
    if not references:
        references = [quote for lag in (24, 1, 72)
                      if (quote := book.hour("DE", cutoff_hour - lag * HOUR, origin, proxy)) is not None]
    seasonal = median(quote.eur for quote in references) if references else None
    values = (
        *(german_values[index] for index in DE_STAGE_INDEX), seasonal,
        *(quote.eur if quote else None for quote in similar),
    )
    return GermanSample(origin, target, values, seasonal,
                        tuple(sorted({ident for quote in references for ident in quote.ids})) if track else (),
                        known.eur if known else None, known.ids if known and track else ())


def de_training_examples(book, samples, cutoff, proxy):
    minimum = cutoff - DE_WINDOW_DAYS * DAY
    rows = []
    for sample in samples:
        if not (minimum <= sample.origin < cutoff and sample.target + HOUR <= cutoff):
            continue
        if sample.seasonal is None or sample.official is not None:
            continue
        observed = book.hour("DE", sample.target, cutoff, proxy)
        if observed is not None:
            rows.append((sample, observed.eur - sample.seasonal))
    return rows


def fit_de_stage(book, samples, cutoff, proxy, params):
    rows = de_training_examples(book, samples, cutoff, proxy)
    if len(rows) < 500 or len({sample.origin for sample, _ in rows}) < 14:
        return None
    matrix = np.asarray([sample.values for sample, _ in rows], dtype=float)
    labels = np.asarray([residual for _, residual in rows])
    data = lgb.Dataset(matrix, label=labels, feature_name=list(DE_FEATURES))
    return lgb.train({**params, "num_leaves": 19}, data, num_boost_round=DE_BOOST_ROUNDS)


def de_predict(booster, samples, threads):
    result = [
        GermanPrediction(sample.official, "official", sample.official_ids) if sample.official is not None else
        GermanPrediction(None, "missing", ())
        for sample in samples
    ]
    prospective = [(index, sample) for index, sample in enumerate(samples)
                   if sample.official is None and sample.seasonal is not None]
    if booster is not None and prospective:
        matrix = np.asarray([sample.values for _, sample in prospective], dtype=float)
        for (index, sample), residual in zip(prospective, booster.predict(matrix, num_threads=threads), strict=True):
            estimate = sample.seasonal + residual
            if np.isfinite(estimate):
                result[index] = GermanPrediction(float(estimate), "forecast", sample.historic_ids)
    return result


def crossfit_de(book, samples, proxy, params, threads):
    """Fit the German stage before the first issue in each consecutive time block."""
    blocks = defaultdict(list)
    epoch = min(sample.origin.astimezone(COPENHAGEN).date() for sample in samples)
    for index, sample in enumerate(samples):
        day = sample.origin.astimezone(COPENHAGEN).date()
        blocks[(day - epoch).days // DE_REFIT_DAYS].append((index, sample))
    result = [None] * len(samples)
    cutoffs = []
    for block in sorted(blocks):
        group = blocks[block]
        cutoff = min(sample.origin for _, sample in group)
        booster = fit_de_stage(book, samples, cutoff, proxy, params)
        if booster is not None:
            cutoffs.append(cutoff)
        stage = de_predict(booster, [sample for _, sample in group], threads)
        for (index, _), prediction in zip(group, stage, strict=True):
            result[index] = prediction
    return result, cutoffs


def coupled_prediction(booster, weather_values, baseline, weather_supported, de_prices, fallback, threads):
    result = np.asarray(fallback, dtype=float).copy()
    matches = [index for index, (supported, quote, base) in enumerate(zip(weather_supported, de_prices, baseline, strict=True))
               if supported and quote.value is not None and base is not None and np.isfinite(base)]
    if matches:
        matrix = np.asarray([(*weather_values[i], de_prices[i].value) for i in matches], dtype=float)
        result[matches] = booster.predict(matrix, num_threads=threads) + np.asarray([baseline[i] for i in matches])
    return result


def charging_regret(estimates, rows, *, horizon_hours=168):
    # Compare simulated two-hour charging choices at the same issue and on the same scored hours.
    grouped = defaultdict(list)
    for estimate, row in zip(estimates, rows, strict=True):
        origin, lead, _, actual, _, _ = row
        if lead <= horizon_hours:
            grouped[origin].append((lead, estimate, actual))
    regret = []
    for points in grouped.values():
        ordered = sorted(points)
        windows = [((left[1] + right[1]) / 2, (left[2] + right[2]) / 2)
                   for left, right in zip(ordered, ordered[1:]) if right[0] == left[0] + 1]
        if windows:
            chosen = min(windows, key=lambda window: window[0])[1]
            regret.append(chosen - min(window[1] for window in windows))
    return {"origins": len(regret), "mean_regret_eur_mwh": float(mean(regret)) if regret else None}
