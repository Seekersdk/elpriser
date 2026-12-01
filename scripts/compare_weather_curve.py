"""Replay held-out DK1 issue days with matched weather and last-known-curve challengers."""

from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path

from ems.config import settings
from ems.db import engine_for, jsonable
from ems.timebase import utc, utcnow
from ems.weather_curve_study import replay


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-start", type=date.fromisoformat, required=True, help="Local issue date (YYYY-MM-DD)")
    parser.add_argument("--fit-days", type=int, default=90)
    parser.add_argument("--holdout-days", type=int, default=28)
    parser.add_argument("--as-of", type=utc, default=None, help="Evaluation cutoff, including UTC offset")
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default stdout)")
    options = parser.parse_args()
    config = settings()
    with engine_for(config).connect() as connection:
        report = replay(connection, options.holdout_start, options.fit_days, options.holdout_days,
                        options.as_of or utcnow(), config.eur_dkk, config.model_threads)
    content = json.dumps(jsonable(report), allow_nan=False, indent=2)
    if options.output:
        options.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
