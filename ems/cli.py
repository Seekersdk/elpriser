import argparse
import json
import logging
import sys

from .config import settings
from .benchmark import compare_baselines
from .db import engine_for, jsonable
from .evaluate import score_pending
from .forecast import generate
from .sources import backfill_weather, weather
from .timebase import HOUR, utc
from .training import train
from .worker import attempt, backfill, cycle, serve_worker, source_job, worker_health


def parse_utc(value):
    return utc(value, assume_utc=True)


def main():
    parser = argparse.ArgumentParser(prog="ems")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("worker", "worker-health", "cycle", "train", "forecast", "evaluate"):
        commands.add_parser(name)
    historic = commands.add_parser("backfill")
    historic.add_argument("start", type=parse_utc)
    historic.add_argument("end", type=parse_utc)
    test = commands.add_parser("backtest")
    test.add_argument("--as-of", type=parse_utc)
    bench = commands.add_parser("compare-baselines")
    bench.add_argument("--as-of", type=parse_utc, action="append", required=True)
    archive = commands.add_parser("weather-run")
    archive.add_argument("run", type=parse_utc)
    archive_bulk = commands.add_parser("weather-backfill")
    archive_bulk.add_argument("start", type=parse_utc)
    archive_bulk.add_argument("end", type=parse_utc)
    archive_bulk.add_argument("--step-days", type=int, default=1)
    obs = commands.add_parser("weather-observations")
    obs.add_argument("start", type=parse_utc)
    obs.add_argument("end", type=parse_utc)
    args = parser.parse_args()
    cfg = settings()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in ("httpx", "httpcore", "openai", "apscheduler.executors.default"):
        logging.getLogger(name).setLevel(logging.WARNING)
    engine = engine_for(cfg)
    if args.command == "worker":
        return serve_worker(engine, cfg)
    if args.command == "worker-health":
        sys.exit(0 if worker_health(engine, max_age=5 * HOUR / 60) else 1)
    actions = {
        "cycle": lambda: cycle(engine, cfg, startup=True),
        "forecast": lambda: attempt(engine, "forecast", lambda: generate(engine, cfg)),
        "evaluate": lambda: attempt(engine, "evaluation", lambda: score_pending(engine)),
        "backfill": lambda: attempt(engine, "backfill", lambda: backfill(engine, cfg, args.start, args.end),
                                    lock_name="prices"),
        "backtest": lambda: train(engine, cfg, cutoff=args.as_of, publish=False),
        "compare-baselines": lambda: compare_baselines(engine, cfg, args.as_of),
        "train": lambda: attempt(engine, "training", lambda: train(engine, cfg)),
        "weather-run": lambda: source_job(engine, "open-meteo-archive",
                                          lambda http: weather(http, cfg, run=args.run)),
        "weather-backfill": lambda: attempt(
            engine, "open-meteo-archive",
            lambda: backfill_weather(engine, cfg, args.start, args.end, args.step_days),
        ),
        "weather-observations": lambda: source_job(engine, "open-meteo-observations",
                                                   lambda http: weather(http, cfg, start=args.start, end=args.end)),
    }
    result = actions[args.command]()
    print(json.dumps(jsonable(result), ensure_ascii=False, indent=2))
    if result.get("state") in {"error", "locked", "insufficient_data", "partial"}:
        sys.exit(1)


if __name__ == "__main__":
    main()
