"""Test German wind forecast improvements and their effect on DK1 pricing."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ems.db import jsonable
from ems.timebase import DAY, HOUR
from scripts.compare_load_signals import CONTROL_FEATURES, LOAD_DELAY, TEST_DAYS, evaluate
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_prospective_restload import GROUPS as PRICE_GROUPS, gas_pressure
from scripts.compare_residual_load import FOLDS, crossfit_components, gas_at, gas_series, load_component_inputs, residual_load
from scripts.compare_wind_regions import DE_CAPACITY, archive_features, crossfit_split, observed_wind


WEIGHTS = np.arange(5) / 4
LEAD_BANDS = ((1, 48), (49, 120), (121, 168))
COMPARISONS = ("original", "regional", "half_regional", "adaptive")
SUBSTITUTIONS = ("perfect_load", "perfect_wind", "perfect_solar")
GROUPS = {name: PRICE_GROUPS[name] for name in ("dk1", "gas")}
for name in (*COMPARISONS, *SUBSTITUTIONS):
    GROUPS[name] = (f"{name}_de_restload_mw",)
    GROUPS[f"{name}_pressure"] = (f"{name}_excess_gw", f"{name}_gas_pressure")
GROUPS["original"], GROUPS["original_pressure"] = PRICE_GROUPS["de"], PRICE_GROUPS["pressure"]
VARIANTS = {name: ("dk1", name, "gas", f"{name}_pressure") for name in COMPARISONS}
GROUP_INDEX = {name: i for i, name in enumerate(GROUPS)}


def best_weight(original, geographic, labels):
    blended = original[:, None] + (geographic - original)[:, None] * WEIGHTS
    errors = np.abs(blended - labels[:, None]).mean(axis=0)
    # Prefer the neutral blend for numerically equal results.
    tied = np.flatnonzero(np.isclose(errors, errors.min(), rtol=0, atol=1e-9))
    return float(WEIGHTS[tied[np.argmin(np.abs(WEIGHTS[tied] - .5))]])


def adaptive_wind(samples, original, regional, actual):
    """Fit the regional share on earlier delivered, published German wind data."""
    origins = np.asarray([row[2][0].timestamp() for row in samples])
    delivery_days = np.asarray([row[1].date().toordinal() for row in samples])
    ready = np.asarray([(row[1] + HOUR + LOAD_DELAY["DE"]).timestamp() for row in samples])
    leads = np.asarray([row[2][1] for row in samples])
    complete = np.isfinite(original) & np.isfinite(regional) & np.isfinite(actual)
    available = np.isfinite(original) & np.isfinite(regional)
    chosen = np.full(len(samples), .5)
    trained = np.zeros(len(samples), dtype=bool)
    for now in np.unique(origins):
        history = complete & (origins < now) & (origins >= now - 56 * DAY.total_seconds()) & (ready <= now)
        for first, last in LEAD_BANDS:
            band = (leads >= first) & (leads <= last)
            prior = history & band
            if len(np.unique(delivery_days[prior])) >= 14:
                current = (origins == now) & band
                chosen[current] = best_weight(original[prior], regional[prior], actual[prior])
                trained[current] = True
    forecasts = original.copy()
    forecasts[available] += chosen[available] * (regional[available] - original[available])
    return forecasts, chosen, trained


def german_component_diagnostics(samples, estimated, measured, wind_options, weights, trained):
    test = np.asarray([any(first <= row[0] < first + TEST_DAYS * DAY for first in FOLDS) for row in samples])
    all_rows = test & np.isfinite(measured).all(axis=1) & np.isfinite(estimated).all(axis=1)
    match = all_rows & np.isfinite(wind_options["regional"])
    if not match.any():
        raise ValueError("No matched regional German wind forecasts")
    errors = {}
    leads = np.asarray([item[2][1] for item in samples])
    for name, wind in wind_options.items():
        wind_error = np.abs(wind - measured[:, 1])
        estimate = estimated[:, 0] - wind - estimated[:, 2]
        restload_error = np.abs(estimate - residual_load(measured))
        errors[name] = {"wind_mae_mw": float(wind_error[match].mean()),
                        "restload_mae_mw": float(restload_error[match].mean()),
                        "wind_mae_by_day_mw": {str(day): float(wind_error[match & ((leads - 1) // 24 + 1 == day)].mean())
                                               for day in range(1, 8) if np.any(match & ((leads - 1) // 24 + 1 == day))}}
    return {"matched_hours": int(match.sum()), "variants": errors,
            "adaptive_fitted_weight_fraction": float(trained[match].mean()),
            "adaptive_avg_regional_weight": float(weights[match].mean())}


def prepare_wind_inputs(directory, *, last_issue=None, extra_cache=None):
    book, samples, observed, retrieved = load_component_inputs(directory, last_issue=last_issue)
    dk1, _, _ = crossfit_components(samples, "DK1", observed["DK1"])
    german, _, _ = crossfit_components(samples, "DE", observed["DE"])
    print("Original DK1 and German components ready", flush=True)
    geographic, run_count = archive_features(directory, samples, {**DE_CAPACITY,
        **read_json(directory / "wind-dk1-capacity.json")["weights_mw"]}, extra_cache=extra_cache)
    split = observed_wind(directory)["DE"]
    regional_components = crossfit_split(samples, "DE", split, geographic["DE"])[1]
    regional = regional_components.sum(axis=1)
    regional[~np.isfinite(np.column_stack(geographic["DE"])).all(axis=1)] = np.nan
    return book, samples, observed, retrieved, dk1, german, regional, run_count


def benchmark(directory):
    book, samples, observed, retrieved, dk1, german, regional, run_count = prepare_wind_inputs(directory)
    actual = np.asarray([observed["DE"].get(item[1], (np.nan,) * 3) for item in samples])
    original = german[:, 1]
    half_regional = np.where(np.isfinite(regional), (original + regional) / 2, original)
    adaptive, weights, trained = adaptive_wind(samples, original, regional, actual[:, 1])
    wind_options = {"original": original, "regional": regional, "half_regional": half_regional, "adaptive": adaptive}
    diagnostics = german_component_diagnostics(samples, german, actual, wind_options, weights, trained)
    print(f"German wind comparison ready across {diagnostics['matched_hours']} hours", flush=True)

    dk1_restload = residual_load(dk1)
    original_de_restload = residual_load(german)
    pretest = [original_de_restload[i] for i, (day, *_) in enumerate(samples) if day < FOLDS[0]]
    threshold = float(np.nanpercentile(pretest, 75))
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    days = sorted(gas)
    gas_by_issue = {origin: gas_at(origin, gas, days) for origin in {item[2][0] for item in samples}}
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    candidates = []
    for i, (day, target, row, _, weather) in enumerate(samples):
        row[2][ttf] = None
        gas_input = gas_by_issue[row[0]]
        load, wind, solar = german[i]
        true_load, true_wind, true_solar = actual[i]
        german_restloads = {
            "original": original_de_restload[i],
            "regional": load - regional[i] - solar if np.isfinite(regional[i]) else original_de_restload[i],
            "half_regional": load - half_regional[i] - solar,
            "adaptive": load - adaptive[i] - solar,
            "perfect_load": true_load - wind - solar,
            "perfect_wind": load - true_wind - solar,
            "perfect_solar": load - wind - true_solar,
        }
        fields = {"dk1": (dk1_restload[i],), "gas": gas_input}
        for name, value in german_restloads.items():
            fields[name] = (value,)
            fields[f"{name}_pressure"] = gas_pressure(value, threshold, gas_input[0])
        candidates.append((day, target, row, tuple(fields[name] for name in GROUPS), weather))

    def complete_components(item):
        return all(np.isfinite(item[3][GROUP_INDEX[name]][0]) for name in SUBSTITUTIONS)

    variants = {**VARIANTS, "charging_reference": ("dk1", "original", "gas")}
    references = {name: ("original", ("dk1", name, "gas", f"{name}_pressure")) for name in SUBSTITUTIONS}
    comparison = evaluate(book, candidates, groups=GROUPS, variants=variants, folds=FOLDS,
                          subsets={"complete_component_observations": complete_components}, test_swaps=references,
                          include_recent=True, charging_horizons=(24, 48),
                          blends={"current_charging_blend": ("charging_reference", "recent_baseline"),
                                  "regional_charging_blend": ("regional", "recent_baseline"),
                                  "adaptive_charging_blend": ("adaptive", "recent_baseline")})
    matched = comparison["subsets"]["complete_component_observations"]
    hindsight = {"rows": matched["rows"], "reference_mae_eur_mwh": matched["mae"]["original"],
                 "substitutions_mae_eur_mwh": {name: matched["mae"][name] for name in SUBSTITUTIONS}}
    # Keep the forecast scores distinct from scores based on measured delivery-hour values.
    for scores in (comparison["scores"], comparison["complete_weather_subset"]["mae"],
                   *(value["scores"] for value in comparison["by_window"].values())):
        for name in SUBSTITUTIONS:
            scores.pop(name, None)
    comparison.pop("subsets")
    report = {"mode": "historical_availability_proxy", "archived_weather_runs": run_count,
              "settlement_retrieved_at": retrieved, "predicted_wind_and_restload": diagnostics,
              "price_comparison": comparison, "frozen_price_model_hindsight": hindsight,
              "assumptions": {"test": "Same July–October issues as previous study",
                              "regional": "Only German wind changes; missing regional wind falls back to original forecast",
                              "adaptive": "Past 56 issue days, delivery interval end plus 2 days availability, "
                                          "weights selected separately for 1–2, 3–5 and 6–7 days, minimum 14 delivery days",
                              "hindsight": "Only one measured German component substituted into the frozen original price model"}}
    (directory / "german-wind-dk1-price.json").write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    benchmark(parser.parse_args().directory)
