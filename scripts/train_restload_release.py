"""Build the frozen restload and gas challenger using the archived backtest inputs."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ems.db import jsonable
from ems.restload import AREAS, COMPONENTS, CONTROL_FEATURES, LOAD_DELAY, PRICE_FEATURES, SEED_ARTIFACT, gas_at, gas_pressure
from ems.timebase import DAY, HOUR, utc
from ems.weather_time import DELIVERY_HOUR
from scripts.compare_no2_hydro_export import read_json
from scripts.compare_residual_load import (
    FOLDS, STAGE_PARAMS, component_inputs, component_labels, crossfit_components, fit_components, gas_series,
    load_component_inputs, residual_load,
)
from scripts.compare_combined_signals import FRESH_DAYS, FRESH_START


PRICE_PARAMS = dict(objective="regression", metric="l1", learning_rate=.045, num_leaves=31,
                    min_data_in_leaf=100, feature_fraction=1., seed=17, num_threads=2,
                    deterministic=True, force_col_wise=True, verbosity=-1)


def build(directory, cutoff, output):
    book, samples, observations, retrieved = load_component_inputs(
        directory, last_issue=FRESH_START + FRESH_DAYS * DAY)
    stage_models, estimates, stage_rows = {}, {}, {}
    for area in AREAS:
        labels = observations[area]
        predictions, _, _ = crossfit_components(samples, area, labels)
        estimates[area] = residual_load(predictions)
        matrices, _ = component_inputs(samples, area, labels)
        fit = component_labels(samples, labels, cutoff, LOAD_DELAY[area])
        if len(fit) < 1000:
            raise ValueError(f"Insufficient training data for {area}")
        models = fit_components(samples, labels, matrices, fit)
        stage_models[area] = {name: model.model_to_string() for name, model in zip(COMPONENTS, models, strict=True)}
        stage_rows[area] = len(fit)
        print(f"{area}: {len(fit)} final component training rows", flush=True)
    prior = [estimates["DE"][i] for i, (day, *_) in enumerate(samples) if day < FOLDS[0]]
    threshold = float(np.nanpercentile(prior, 75))
    gas = gas_series(read_json(directory / "gas-daily-energinet-source.json"))
    days = sorted(gas)
    gas_by_issue = {row[0]: gas_at(row[0], gas, days) for _, _, row, _, _ in samples}
    ttf = CONTROL_FEATURES.index("ttf_front_eur_mwh")
    matrix, targets = [], []
    for i, (_, target, row, _, _) in enumerate(samples):
        if row[0] >= cutoff or target + HOUR + 2 * DAY > cutoff:
            continue
        price = book.hour("DK1", target, cutoff, proxy=True)
        if price is None:
            continue
        control = list(row[2])
        control[ttf] = None
        known_gas = gas_by_issue[row[0]]
        dk1, de = (estimates[area][i] for area in AREAS)
        matrix.append([*control, dk1, de, *known_gas, *gas_pressure(de, threshold, known_gas[0])])
        targets.append(price.eur - row[4])
    if len(matrix) < 1000 or not np.isfinite(threshold):
        raise ValueError("Insufficient time-correct price training data")
    price = lgb.train(PRICE_PARAMS, lgb.Dataset(np.asarray(matrix, dtype=float), label=targets,
                                               feature_name=list(PRICE_FEATURES)), num_boost_round=240)
    artifact = {"schema": 1, "booster": price.model_to_string(), "feature_names": PRICE_FEATURES,
                "component_boosters": stage_models, "german_threshold_mw": threshold,
                "training": {"cutoff": cutoff, "price_rows": len(targets), "component_rows": stage_rows,
                             "observation_snapshot": retrieved, "weather_alignment": DELIVERY_HOUR,
                             "availability": "historical_availability_proxy", "price_parameters": PRICE_PARAMS,
                             "component_parameters": STAGE_PARAMS}}
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(jsonable(artifact), allow_nan=False, separators=(",", ":")).encode()
    output.write_bytes(gzip.compress(data, mtime=0))
    print(f"Built {output.name} from {len(targets)} price rows; {output.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--cutoff", required=True, type=utc)
    parser.add_argument("--output", type=Path, default=SEED_ARTIFACT)
    args = parser.parse_args()
    build(args.directory, args.cutoff, args.output)
