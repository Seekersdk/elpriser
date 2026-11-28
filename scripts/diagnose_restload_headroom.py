"""Measure the effect of replacing selected DK1 inputs with realized values."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ems.db import jsonable
from ems.features import QUARTER
from ems.timebase import COPENHAGEN, DAY, HOUR, hours_between, local_midnight
from scripts.compare_load_signals import CONTROL_FEATURES, LOAD_DELAY, TEST_DAYS, evaluate
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_no2_price_signals import capacity_at, capacity_versions
from scripts.compare_prospective_restload import GROUPS as PRICE_GROUPS, gas_pressure, observed_restload
from scripts.compare_residual_load import AREAS, FOLDS, crossfit_components, gas_at, gas_series, load_component_inputs, residual_load


BASE = ("dk1", "de", "gas", "pressure")
BASE_WITH_CAPACITY = (*BASE, "capacity")
GROUPS = {name: PRICE_GROUPS[name] for name in BASE_WITH_CAPACITY}
for group in ("dk1", "de", "pressure", "capacity"):
    GROUPS[f"actual_{group}"] = tuple(f"actual_{feature}" for feature in GROUPS[group])
INDEX = {name: i for i, name in enumerate(GROUPS)}
REFERENCES = {"forecast": BASE, "forecast_with_capacity": BASE_WITH_CAPACITY}
SCENARIOS = {
    "perfect_de": ("forecast", ("dk1", "actual_de", "gas", "actual_pressure")),
    "perfect_dk1": ("forecast", ("actual_dk1", "de", "gas", "pressure")),
    "perfect_both": ("forecast", ("actual_dk1", "actual_de", "gas", "actual_pressure")),
    "perfect_skagerrak": ("forecast_with_capacity", (*BASE, "actual_capacity")),
    "perfect_all_three": ("forecast_with_capacity", ("actual_dk1", "actual_de", "gas", "actual_pressure", "actual_capacity")),
}


def final_capacity_day(versions, day):
    """Return the complete delivery-day limit summary and its latest publication time."""
    end = local_midnight(day + DAY)
    periods = (hour + offset * QUARTER for hour in hours_between(local_midnight(day), end) for offset in range(4))
    selected = []
    for target in periods:
        rows = versions.get(target, ())
        if not rows:
            return None
        selected.append(max(rows, key=lambda row: row[0]))
    revisions, imports, exports = zip(*selected, strict=True)
    return max(revisions), (min(imports), mean(imports), min(exports), mean(exports))


def paired(row):
    return all(np.isfinite(values).all() for values in row[3])


def fit_is_available(item, cutoff, latest_publication):
    target = item[1]
    return (paired(item) and target + HOUR + max(LOAD_DELAY.values()) <= cutoff
            and latest_publication[target.astimezone(COPENHAGEN).date()] <= cutoff)


def paired_scores(report):
    results = {}
    for subset, metrics in report["subsets"].items():
        if not metrics["rows"]:
            continue
        scores = metrics["mae"]
        results[subset] = {
            "rows": metrics["rows"], "mae_eur_mwh": scores,
            "gain_eur_mwh": {name: scores[reference] - scores[name] for name, (reference, _) in SCENARIOS.items()},
        }
    return results


def benchmark(directory):
    book, samples, observed, retrieved = load_component_inputs(directory)
    forecast = {}
    for area in AREAS:
        estimates, _, _ = crossfit_components(samples, area, observed[area])
        forecast[area] = residual_load(estimates)
        print(f"{area}: forecasts built without realized delivery-hour inputs", flush=True)
    actual = {area: {target: observed_restload(values) for target, values in rows.items()}
              for area, rows in observed.items()}
    pretest = [forecast["DE"][i] for i, (day, *_) in enumerate(samples) if day < FOLDS[0]]
    threshold = float(np.nanpercentile(pretest, 75))
    old = read_json(directory / "skagerrak-jao-source.json")["records"]
    extension = read_json(directory / "skagerrak-jao-extension.json")["records"]
    capacity = capacity_versions([*old, *extension])
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    gas_days = sorted(gas)
    origins = {item[2][0] for item in samples}
    prices_by_issue = {origin: gas_at(origin, gas, gas_days) for origin in origins}
    known_limits = {origin: capacity_at(capacity, origin) for origin in origins}
    delivery_dates = {item[1].astimezone(COPENHAGEN).date() for item in samples}
    final_limits = {day: final_capacity_day(capacity, day) for day in delivery_dates}
    latest_publication = {day: value[0] for day, value in final_limits.items() if value is not None}
    missing_limits = (np.nan,) * len(GROUPS["capacity"])
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    candidates = []
    for i, (day, target, row, _, weather) in enumerate(samples):
        row[2][ttf] = None
        origin = row[0]
        gas_input = prices_by_issue[origin]
        realized_de = actual["DE"].get(target, np.nan)
        delivery_limits = final_limits[target.astimezone(COPENHAGEN).date()]
        fields = {"dk1": (forecast["DK1"][i],), "de": (forecast["DE"][i],), "gas": gas_input,
                  "pressure": gas_pressure(forecast["DE"][i], threshold, gas_input[0]), "capacity": known_limits[origin],
                  "actual_dk1": (actual["DK1"].get(target, np.nan),), "actual_de": (realized_de,),
                  "actual_pressure": gas_pressure(realized_de, threshold, gas_input[0]),
                  "actual_capacity": delivery_limits[1] if delivery_limits else missing_limits}
        candidates.append((day, target, row, tuple(fields[name] for name in GROUPS), weather))

    subsets = {"all_matched": paired}
    subsets.update({f"day_{day}": lambda item, day=day: (item[2][1] - 1) // 24 + 1 == day and paired(item)
                    for day in range(1, 8)})
    subsets.update({first.isoformat(): lambda row, first=first: first <= row[0] < first + TEST_DAYS * DAY and paired(row)
                    for first in FOLDS})
    subsets["high_forecast_de_restload"] = lambda item: item[3][INDEX["de"]][0] >= threshold and paired(item)
    subsets["low_forecast_import_limit"] = lambda item: item[3][INDEX["capacity"]][0] <= 1000 and paired(item)

    print("Testing substitutions in frozen price models", flush=True)
    frozen = evaluate(book, candidates, groups=GROUPS, variants=REFERENCES, folds=FOLDS, subsets=subsets,
                      test_swaps=SCENARIOS)
    print("Fitting models on a common subset with historically eligible realized inputs", flush=True)
    retrained = evaluate(book, candidates, groups=GROUPS, folds=FOLDS, subsets=subsets,
                         variants={**REFERENCES, **{name: selected for name, (_, selected) in SCENARIOS.items()}},
                         fit_filter=lambda item, cutoff: fit_is_available(item, cutoff, latest_publication))
    report = {
        "mode": "hindsight_diagnostic", "reference_variants": {name: reference for name, (reference, _) in SCENARIOS.items()},
        "german_restload_threshold_mw": threshold, "measurements_retrieved_at": retrieved,
        "frozen_model": paired_scores(frozen), "retrained_models": paired_scores(retrained),
        "frozen_full_reference_mae_eur_mwh": frozen["scores"]["forecast"]["mae"],
        "source_coverage": retrained["load_feature_test_coverage"],
        "training_rows_by_fold": {key: value["training_rows"] for key, value in retrained["by_window"].items()},
        "assumptions": {
            "hindsight": "Realized restload and delivery-day capacity enter test inputs only for diagnostics",
            "retrained_fit": "Common rows with both restload estimates and all realized inputs released by fit cutoff; "
                             "past outcomes subject to delivery and assumed publication delay",
            "forecast_capacity": "Most recent eligible revision of the normally known next-day Skagerrak curve",
            "realized_capacity": "Latest available complete Skagerrak limit curve for the actual delivery day; "
                                 "market capacity, not metered flow or physical outage",
            "validation": "Same four July–October cohorts as the prospective study; published day-ahead hours excluded",
        },
    }
    (directory / "dk1-restload-headroom.json").write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    benchmark(parser.parse_args().directory)
