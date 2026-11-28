"""Validate combined physical price features and fixed blends on matched DK1 hours."""

from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path

from ems.db import jsonable
from ems.timebase import DAY, local_midnight
from scripts.compare_load_signals import CONTROL_FEATURES, evaluate
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_no2_price_signals import (
    GROUPS as NO2_GROUPS, capacity_at, capacity_versions, download_capacity, reservoir_at, reservoir_versions,
)
from scripts.compare_residual_load import FOLDS, GAS_FEATURES, GROUPS, gas_at, gas_series, prepare_samples


FRESH_START = date(2026, 11, 11)
FRESH_DAYS = 4
CORE = ("dk1", "de", "gas")
FEATURE_GROUPS = {"dk1": GROUPS["dk1"], "de": GROUPS["de"], "gas": GAS_FEATURES, **NO2_GROUPS}
VARIANTS = {
    "control": (),
    "restloads_and_gas": CORE,
    "gas_restloads_and_reservoir": (*CORE, "reservoir"),
    "gas_restloads_and_capacity": (*CORE, "capacity"),
    "all_signals": (*CORE, "reservoir", "capacity"),
}
BLENDS = {
    "seasonal_blend": ("restloads_and_gas", "seasonal_baseline"),
    "recent_blend": ("restloads_and_gas", "recent_baseline"),
}


def benchmark(directory):
    original_capacity = read_json(directory / "skagerrak-jao-source.json")["records"]
    extra_capacity = read_json(directory / "skagerrak-jao-extension.json")["records"]
    capacity = capacity_versions([*original_capacity, *extra_capacity])
    reservoir = reservoir_versions(read_json(directory / "no2-reservoirs-source.json"))
    reservoir_dates = [row[0] for row in reservoir]
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    gas_days = sorted(gas)
    book, samples, restloads, diagnostics, _, _ = prepare_samples(
        directory, last_issue=FRESH_START + (FRESH_DAYS - 1) * DAY,
    )
    ttf_index = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    features = {}
    candidates = []
    for index, (day, target, row, _, weather) in enumerate(samples):
        origin = row[0]
        if origin not in features:
            features[origin] = (gas_at(origin, gas, gas_days),
                                reservoir_at(reservoir, reservoir_dates, origin),
                                capacity_at(capacity, origin))
        row[2][ttf_index] = None
        groups = ((restloads["DK1"][index],), (restloads["DE"][index],), *features[origin])
        candidates.append((day, target, row, groups, weather))

    shared = dict(groups=FEATURE_GROUPS, variants=VARIANTS, include_recent=True, blends=BLENDS)
    comparisons = evaluate(book, candidates, folds=FOLDS, **shared)
    confirmation = evaluate(book, candidates, folds=(FRESH_START,), window_lengths={FRESH_START: FRESH_DAYS}, **shared)
    report = {
        "mode": "historical_availability_proxy",
        "reused_holdouts": comparisons,
        "additional_holdout": confirmation,
        "component_forecast": diagnostics,
        "assumptions": {
            "capacity": "latest next-day JAO Skagerrak summary as of issuance",
            "gas": "Energinet THE price eligible after two local calendar days",
            "reservoir": "NVE weekly seasonal anomaly and change; Thursday-or-later availability proxy",
            "weather": "original archived ECMWF runs eligible after eight hours",
            "historic_revisions_reconstructed": False,
            "blend": "equal weights fixed before comparison",
            "fresh_origin_days": FRESH_DAYS,
        },
    }
    (directory / "combined-signals-backtest.json").write_text(
        json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--extend-capacity", action="store_true")
    args = parser.parse_args()
    if args.extend_capacity:
        download_capacity(args.directory / "skagerrak-jao-extension.json",
                          start=local_midnight(date(2026, 11, 6)),
                          end=local_midnight(FRESH_START + (FRESH_DAYS + 1) * DAY))
    else:
        benchmark(args.directory)
