"""Replay held-out DK1 issue days with matched weather and last-known-curve challengers."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime

import lightgbm as lgb
import numpy as np
from sqlalchemy import and_, case, func, or_, select

from ems.battery import WINDOW_HOURS, best_cycle, window_prices
from ems.features import GRID, INDICATORS, QUARTER, WEATHER, PriceBook, SignalBook, feature_row
from ems.germany import GERMANY_FEATURES, MIN_FIT_ORIGINS, MIN_TEST_ORIGINS, germany_row
from ems.known_curve import CURVE_FEATURES, SPREAD_FEATURES, curve_features, known_curve
from ems.schema import runs, signals
from ems.sources import WEATHER_AREAS
from ems.timebase import COPENHAGEN, DAY, HOUR, floor_hour, hours_between, local_midnight, utc
from ems.weather_time import DELIVERY_HOUR, INTERVAL_SUFFIX, OPEN_METEO, PRECEDING_HOUR, SOURCE_HOUR


VARIANTS = {
    "control": (SOURCE_HOUR, ()),
    "corrected_weather": (DELIVERY_HOUR, ()),
    "known_dk1_curve": (SOURCE_HOUR, CURVE_FEATURES),
    "known_dk1_curve_and_de_spread": (SOURCE_HOUR, (*CURVE_FEATURES, *SPREAD_FEATURES)),
}


@dataclass
class Sample:
    origin: datetime
    target: datetime
    day: int
    actual: float
    baseline: float
    weather: dict
    curve: dict


def issue_archive(conn, start, end, as_of):
    """Choose one real issuance per local date before inspecting its inputs or outcomes."""
    query = select(runs.c.created_at, runs.c.anchor, runs.c.cycle_id).distinct().where(
        runs.c.area == "DK1", runs.c.created_at >= start, runs.c.created_at < end,
        runs.c.created_at <= as_of,
    ).order_by(runs.c.created_at, runs.c.cycle_id, runs.c.anchor)
    days = {}
    for created, anchor, cycle in conn.execute(query):
        origin = utc(created, assume_utc=True)
        days.setdefault(origin.astimezone(COPENHAGEN).date(), (origin, utc(anchor, assume_utc=True), cycle))
    return list(days.values())


def eligible_days(book, origin, anchor, label_cutoff, training, excluded):
    """Only score complete local delivery days fully inside the issued 168-hour forecast."""
    first = anchor.astimezone(COPENHAGEN).date()
    for offset in range(7):
        start, end = local_midnight(first + offset * DAY), local_midnight(first + (offset + 1) * DAY)
        if start < max(origin, anchor) or end > anchor + 168 * HOUR:
            excluded["partial_horizon_day"] += 1
            continue
        if training and end > label_cutoff:
            excluded["overlaps_holdout"] += 1
            continue
        grid = list(hours_between(start, end))
        if any((row := book.native("DK1", target + i * QUARTER, origin)) and row["eur_mwh"] is not None
               for target in grid for i in range(4)):
            excluded["already_official_or_partial_price"] += 1
            continue
        labels = [book.hour("DK1", target, label_cutoff) for target in grid]
        if any(price is None for price in labels):
            excluded["unavailable_labels"] += 1
            continue
        yield offset + 1, list(zip(grid, (price.eur for price in labels), strict=True))


def issue_signals(conn, origin, start, end):
    """Fetch only the visible revisions that can win a feature lookup at this fixed issue."""
    c = signals.c
    target_hours = and_(c.start >= start, c.start < end)
    forecast = or_(
        and_(c.name.in_(WEATHER), c.area.in_(WEATHER_AREAS),
             c.start >= start - HOUR, c.start < end + HOUR),
        and_(c.name.in_(GRID), c.area == "DK1", target_hours),
        and_(c.name == "load_mw", c.area == "DE", target_hours),
    )
    load_hour = floor_hour(origin) - 2 * HOUR
    recent_load = and_(c.kind == "observation", c.area == "DE", c.name == "load_mw",
                       c.start >= load_hour, c.start < load_hour + HOUR)
    # Match the 30-day live input window for the monthly industry index and the other indicators.
    indicators = and_(c.kind == "indicator", c.start >= origin - 30 * DAY, c.start <= origin,
                      c.name.in_(("de_industry_output_index", *(name for name, _, _ in INDICATORS))))
    # Old and new Open-Meteo rows at the same raw timestamp denote different delivery hours.
    # Other providers keep the stored start in both views. Keep one winner per representation,
    # then hand the ordered rows to SignalBook for the final cross-representation selection.
    meteo_interval = and_(c.source.in_(OPEN_METEO), c.name.in_(PRECEDING_HOUR))
    representation = case(
        (and_(meteo_interval, c.source_version.endswith(INTERVAL_SUFFIX, autoescape=True)), 2),
        (meteo_interval, 1), else_=0,
    )
    rank = func.row_number().over(
        partition_by=(c.area, c.name, c.kind, c.start, representation),
        order_by=(c.available_at.desc(), c.id.desc()),
    )
    candidates = select(c.id, rank.label("rank")).where(
        c.retrieved_at <= origin, c.available_at <= origin,
        or_(and_(c.kind == "forecast", forecast), recent_load, indicators),
    ).subquery()
    query = select(c.id, c.source, c.name, c.area, c.kind, c.start, c.end, c.value, c.available_at,
                   c.availability_basis, c.source_version).join(candidates, candidates.c.id == c.id).where(
        candidates.c.rank == 1
    ).order_by(c.available_at, c.id)
    return SignalBook(conn.execute(query).mappings(), weather_alignment=SOURCE_HOUR)


def collect(conn, book, issues, split, as_of):
    samples = {"fit": [], "holdout": []}
    exclusions = {part: Counter() for part in samples}
    for origin, anchor, _ in issues:
        part = "fit" if origin < split else "holdout"
        training = part == "fit"
        excluded = exclusions[part]
        days = list(eligible_days(book, origin, anchor, split if training else as_of, training, excluded))
        if not days:
            continue
        # Query at the actual issue so later downloads, including reconstructed runs, cannot appear.
        targets = [target for _, labels in days for target, _ in labels]
        original = issue_signals(conn, origin, targets[0], targets[-1] + HOUR)
        views = {SOURCE_HOUR: original, DELIVERY_HOUR: original.with_weather_alignment(DELIVERY_HOUR)}
        curve = known_curve(book, origin)
        for day, labels in days:
            rows = []
            for target, actual in labels:
                # germany_row discards the DK1 weather in the common price/calendar vector and reads
                # all three locations from the selected view.
                base, baseline, _, _ = feature_row(book, original, origin, target, focus_germany=True)
                if baseline is None:
                    break
                weather = {}
                for alignment, view in views.items():
                    values, supported, _ = germany_row(book, view, origin, target, base)
                    if supported:
                        weather[alignment] = values
                if len(weather) != 2:
                    break
                rows.append(Sample(origin, target, day, actual, baseline, weather, curve_features(curve, target)))
            if len(rows) == len(labels):
                samples[part].extend(rows)
            else:
                excluded["incomplete_baseline_or_paired_weather"] += 1
    return samples, exclusions


def counts(rows):
    return {"origins": len({row.origin for row in rows}), "hours": len(rows),
            "delivery_days": len({(row.origin, row.day) for row in rows})}


def day_scores(predictions, rows, eur_dkk):
    groups = defaultdict(list)
    for predicted, row in zip(predictions, rows, strict=True):
        groups[row.day, row.origin].append((row.target, row.actual, float(predicted)))
    per_day = defaultdict(list)
    for (day, _), group in groups.items():
        _, actual, estimates = zip(*sorted(group), strict=True)
        actual_windows = window_prices(actual, WINDOW_HOURS)
        buy, sell, _ = best_cycle(window_prices(estimates, WINDOW_HOURS), WINDOW_HOURS)
        realized = actual_windows[sell] - actual_windows[buy] if buy is not None else 0.0
        _, _, ideal = best_cycle(actual_windows, WINDOW_HOURS)
        errors = sum(abs(a - p) for a, p in zip(actual, estimates, strict=True))
        per_day[day].append((len(actual), errors, ideal - realized))
    result = {}
    for day in range(1, 8):
        values = per_day[day]
        hours = sum(v[0] for v in values)
        result[str(day)] = {
            "hours": hours, "cycles": len(values),
            "mae_oere_kwh": sum(v[1] for v in values) * eur_dkk / (10 * hours) if hours else None,
            "missed_spread_oere_kwh": sum(v[2] for v in values) * eur_dkk / (10 * len(values)) if values else None,
        }
    return result


def evaluate(samples, eur_dkk, threads):
    fit, test = samples["fit"], samples["holdout"]
    params = dict(objective="regression_l1", learning_rate=.045, num_leaves=23, min_data_in_leaf=80,
                  feature_fraction=1., seed=17, num_threads=threads, deterministic=True,
                  force_col_wise=True, verbosity=-1)
    variants = {}
    for name, (alignment, extra) in VARIANTS.items():
        # All fitted variants see the exact same rows. Missing curve values remain missing.
        coverage = {}
        for part, rows in samples.items():
            active = [r for r in rows if all(r.curve[key] is not None for key in extra)]
            coverage[part] = counts(active)
        variant = variants[name] = {"input_coverage": coverage}
        if coverage["fit"]["origins"] < MIN_FIT_ORIGINS or coverage["holdout"]["origins"] < MIN_TEST_ORIGINS:
            variant["state"] = "insufficient_archive"
            continue
        def matrix(rows):
            return np.asarray([[*r.weather[alignment], *(r.curve[key] for key in extra)] for r in rows], dtype=float)

        model = lgb.train(params, lgb.Dataset(matrix(fit), label=[r.actual - r.baseline for r in fit],
                                              feature_name=[*GERMANY_FEATURES, *extra]), num_boost_round=160)
        estimates = model.predict(matrix(test), num_threads=threads) + np.asarray([r.baseline for r in test])
        variant.update(state="scored", day_scores=day_scores(estimates, test, eur_dkk))
    return variants


def replay(conn, holdout_start, fit_days, holdout_days, as_of, eur_dkk, threads):
    if min(fit_days, holdout_days) <= 0:
        raise ValueError("Study windows must be positive")
    start = local_midnight(holdout_start - fit_days * DAY)
    split = local_midnight(holdout_start)
    end = local_midnight(holdout_start + holdout_days * DAY)
    issues = issue_archive(conn, start, end, as_of)
    fit_issues = sum(origin < split for origin, _, _ in issues)
    observed = {"fit": fit_issues, "holdout": len(issues) - fit_issues}
    report = {
        "state": "insufficient_archive", "coverage_state": "not_evaluated", "archived_origin_days": observed,
        "fit_start": start, "holdout_start": split, "holdout_end_exclusive": end, "evaluated_as_of": as_of,
        "required_supported_origin_days": {"fit": MIN_FIT_ORIGINS, "holdout": MIN_TEST_ORIGINS},
        "issuances": [{"origin": origin, "anchor": anchor, "cycle_id": cycle} for origin, anchor, cycle in issues],
        "paired_samples": None, "excluded_days": None, "eur_dkk": eur_dkk,
        "variants": {name: {"state": "insufficient_archive", "input_coverage": None} for name in VARIANTS},
        "method": "First archived cycle per Copenhagen issue date; availability and retrieval by issue. "
                  "Fit labels observed by holdout start; holdout labels observed by evaluation time. "
                  "All variants use identical rows with complete paired weather and complete unknown delivery days. "
                  "Day 1 is the local date of the archived anchor, limited to its next 168 UTC hours. "
                  "One ordered 2h charge and 2h discharge per day or idle, spot prices before costs. "
                  "Overlapping issue days are not independent trials.",
    }
    if observed["fit"] < MIN_FIT_ORIGINS or observed["holdout"] < MIN_TEST_ORIGINS:
        return report
    book = PriceBook.load(conn, start - 35 * DAY, max(anchor for _, anchor, _ in issues) + 7 * DAY,
                          as_of, ["DK1", "DE"])
    samples, exclusions = collect(conn, book, issues, split, as_of)
    variants = evaluate(samples, eur_dkk, threads)
    report.update(coverage_state="evaluated", paired_samples={part: counts(rows) for part, rows in samples.items()},
                  excluded_days=exclusions, variants=variants)
    if any(v["state"] == "scored" for v in variants.values()):
        report["state"] = "scored"
    return report
