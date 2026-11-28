"""Test DK1 price drivers using only inputs available at each simulated issue."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ems.db import jsonable
from ems.timebase import DAY
from scripts.compare_combined_signals import FRESH_DAYS, FRESH_START
from scripts.compare_load_signals import CONTROL_FEATURES, LOAD_DELAY, TEST_DAYS, evaluate
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_no2_price_signals import capacity_at, capacity_versions
from scripts.compare_residual_load import (
    AREAS, FOLDS, GAS_FEATURES, GROUPS, crossfit_components, crossfit_targets, gas_at, gas_series,
    load_component_inputs, residual_load,
)


GROUPS = {**GROUPS, "gas": GAS_FEATURES, "direct_dk1": ("dk1_direct_restload_mw",),
          "direct_de": ("de_direct_restload_mw",),
          "pressure": ("de_excess_restload_gw", "de_excess_restload_times_the")}
VARIANTS = {
    "control": (),
    "dk1_restload": ("dk1",),
    "de_restload": ("de",),
    "both_restloads": ("dk1", "de"),
    "de_restload_and_gas": ("de", "gas"),
    "both_restloads_and_gas": ("dk1", "de", "gas"),
    "both_restloads_gas_and_capacity": ("dk1", "de", "gas", "capacity"),
    "both_restloads_gas_and_pressure": ("dk1", "de", "gas", "pressure"),
    "direct_restloads_and_gas": ("direct_dk1", "direct_de", "gas"),
}
BLENDS = {name: (model, "recent_baseline") for name, model in (
    ("current_charging_blend", "both_restloads_and_gas"), ("de_restload_blend", "de_restload_and_gas"),
    ("pressure_blend", "both_restloads_gas_and_pressure"), ("direct_restload_blend", "direct_restloads_and_gas"),
)}


def observed_restload(values):
    load, wind, solar = values
    return load - wind - solar


def gas_pressure(restload_mw, threshold_mw, gas_eur_mwh):
    excess_gw = np.maximum(0, restload_mw - threshold_mw) / 1000
    return excess_gw, excess_gw * gas_eur_mwh


def restload_accuracy(samples, measured, separate, direct):
    matched = [(i, target, (row[1] - 1) // 24 + 1) for i, (day, target, row, _, _) in enumerate(samples)
               if target in measured and np.isfinite(separate[i]) and np.isfinite(direct[i])
               and any(first <= day < first + TEST_DAYS * DAY for first in FOLDS)]
    if not matched:
        raise ValueError("No matched forecasts for measuring restload accuracy")
    indexes, hours, leads = zip(*matched, strict=True)
    truth = np.asarray([observed_restload(measured[hour]) for hour in hours])
    errors = np.abs(np.column_stack((separate, direct))[list(indexes)] - truth[:, None])
    report = {"rows": len(indexes), "by_day": {}}
    report["mae_mw"] = dict(zip(("separate_components", "direct"), errors.mean(axis=0).tolist(), strict=True))
    leads = np.asarray(leads)
    for day in range(1, 8):
        mask = leads == day
        if mask.any():
            report["by_day"][str(day)] = dict(zip(("separate_components", "direct"),
                                                 errors[mask].mean(axis=0).tolist(), strict=True))
    return report


def benchmark(directory):
    book, samples, observed, retrieved = load_component_inputs(directory, last_issue=FRESH_START + (FRESH_DAYS - 1) * DAY)
    print(f"Historical price and weather features prepared for {len(samples)} rows", flush=True)
    estimates, direct_estimates, component_report = {}, {}, {}
    for area in AREAS:
        measurements = observed[area]
        components, _, counts = crossfit_components(samples, area, measurements)
        signed_labels = {hour: (observed_restload(values),) for hour, values in measurements.items()}
        direct, _, _ = crossfit_targets(samples, area, signed_labels)
        estimates[area], direct_estimates[area] = residual_load(components), direct[:, 0]
        component_report[area] = restload_accuracy(samples, measurements, estimates[area], direct_estimates[area])
        component_report[area]["training_rows_by_refit"] = counts
        print(f"{area}: separate and direct restload predictions ready", flush=True)

    old_capacity = read_json(directory / "skagerrak-jao-source.json")["records"]
    extended_capacity = read_json(directory / "skagerrak-jao-extension.json")["records"]
    capacity = capacity_versions([*old_capacity, *extended_capacity])
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    gas_days = sorted(gas)
    origins = {item[2][0] for item in samples}
    by_issue = {origin: (capacity_at(capacity, origin), gas_at(origin, gas, gas_days)) for origin in origins}
    pretest = [estimates["DE"][i] for i, (day, *_) in enumerate(samples) if day < FOLDS[0]]
    german_threshold = float(np.nanpercentile(pretest, 75))
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    candidates = []
    group_indexes = {name: i for i, name in enumerate(GROUPS)}
    for i, (day, target, row, _, weather) in enumerate(samples):
        row[2][ttf] = None
        known_capacity, known_gas = by_issue[row[0]]
        features = {"dk1": (estimates["DK1"][i],), "de": (estimates["DE"][i],),
                    "direct_dk1": (direct_estimates["DK1"][i],), "direct_de": (direct_estimates["DE"][i],),
                    "capacity": known_capacity, "gas": known_gas,
                    "pressure": gas_pressure(estimates["DE"][i], german_threshold, known_gas[0])}
        candidates.append((day, target, row, tuple(features[name] for name in GROUPS), weather))
    subsets = {"high_expected_german_restload": lambda row: row[3][group_indexes["de"]][0] >= german_threshold,
               "low_known_skagerrak_import_capacity": lambda row: row[3][group_indexes["capacity"]][0] <= 1000}
    options = dict(groups=GROUPS, variants=VARIANTS, include_recent=True, blends=BLENDS, subsets=subsets,
                   charging_horizons=(24, 48))
    main = evaluate(book, candidates, folds=FOLDS, **options)
    november = evaluate(book, candidates, folds=(FRESH_START,), window_lengths={FRESH_START: FRESH_DAYS}, **options)
    report = {
        "mode": "historical_availability_proxy", "main": main, "november_check": november,
        "restload_accuracy": component_report, "german_restload_p75_mw_before_july_test": german_threshold,
        "historical_labels_retrieved_at": retrieved, "label_delay_days": {a: d.days for a, d in LOAD_DELAY.items()},
        "assumptions": {
            "issue": "14:00 Europe/Copenhagen, first forecast hour is midnight after the normally known day-ahead period",
            "weather": "Archived ECMWF runs available after an eight-hour allowance",
            "gas": "Energinet THE available at D+2, original quote timestamps not reconstructed",
            "capacity": "Publish-time-filtered Skagerrak limits for the day after issue; delivery-day proxy for later hours",
            "historical_outcomes": "Training labels subject to delivery and availability delays; original revisions unavailable",
            "charging": "Realized premium for the predicted cheapest two consecutive hours among first 24, 48 or 168 hours",
            "november_check": "Four origins with a non-overlapping delivery period vs October, reused from previous study",
        },
    }
    path = directory / "prospective-restload-analysis.json"
    path.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    benchmark(parser.parse_args().directory)
