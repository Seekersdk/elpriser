"""Monthly D-2 calibration for the AI server's two frozen Chronos price curves."""
from datetime import datetime
import hashlib

import lightgbm as lgb
import numpy as np

from ems.timebase import COPENHAGEN, DAY, local_midnight
from scripts.chronos_live_archive import CONTROL, CANDIDATE, FX, ROOT, append, delivery_days, read
from pathlib import Path

SHADOW = ROOT / "p90-shadow-v1"
MODELS = (CONTROL, CANDIDATE)
LIMIT = 300.0
PARAMS = dict(objective="quantile", alpha=.9, num_leaves=9, max_depth=4, learning_rate=.04,
              min_data_in_leaf=96, num_threads=2, verbosity=-1, seed=51, deterministic=True,
              force_col_wise=True)
FEATURES = ["raw_p90_ore_kwh", "median_ore_kwh", "local_hour", "local_weekday"]


def features(times, raw, median):
    local = [t.astimezone(COPENHAGEN) for t in times]
    x = np.column_stack((raw, median, [t.hour for t in local], [t.weekday() for t in local]))
    if not np.isfinite(x).all():
        raise ValueError("Non-finite D-2 calibration input")
    return x


def training_rows(cutoff):
    from ems.timebase import HOUR
    seen = set()
    for c in read(Path("five-year/curves.json.gz"))["curves"]:
        start = datetime.fromisoformat(c["start"])
        day = start.astimezone(COPENHAGEN).date()
        if local_midnight(day + DAY) > cutoff:
            continue
        origin = datetime.fromisoformat(c["issue"])
        if day != origin.astimezone(COPENHAGEN).date() + 2 * DAY or day in seen:
            raise ValueError("Unexpected historical forecast origin")
        seen.add(day)
        times = [start + i*HOUR for i in dict(delivery_days(start))[day]]
        n = len(times)
        de = read(Path("regional-viking-v1/price-de") / (c["issue"][:10] + ".json.gz"))
        if de["issue"] != c["issue"] or de["start"] != c["start"]:
            raise ValueError("Historical model pair mismatch")
        pairs = {CONTROL: (c["details"]["chronos_weather"]["p90"], c["p50"]["chronos_weather"]),
                 CANDIDATE: (de["models"]["de"]["p90"], de["models"]["de"]["p50"])}
        for model, (raw, median) in pairs.items():
            yield model, day, features(times, np.array(raw[:n])*FX, np.array(median[:n])*FX), np.array(c["actual"][:n])*FX
    for p in sorted((SHADOW/"scores").glob("*.json.gz")):
        score = read(p)
        if datetime.fromisoformat(score["recorded_at"]) >= cutoff:
            continue
        issue = read(SHADOW/"issues"/p.name)
        times = [datetime.fromisoformat(s) for s in issue["starts_utc"]]
        day = times[0].astimezone(COPENHAGEN).date()
        if score["cycle_id"] != issue["cycle_id"] or day in seen or local_midnight(day+DAY)>cutoff:
            continue
        seen.add(day)
        for model, m in issue["models"].items():
            yield model, day, features(times, m["raw"], m["median"]), np.array(score["actual_ore_kwh"])


def calibration(day):
    month = day.strftime("%Y-%m")
    path = SHADOW/"calibration"/(month+".json.gz")
    if path.exists():
        return read(path)
    cutoff = local_midnight(day.replace(day=1) - 2*DAY)
    samples = {m: [] for m in MODELS}
    for model, d, x, y in training_rows(cutoff):
        if not np.isfinite(y).all() or len(y)!=len(x):
            raise ValueError(f"Incomplete training prices for {d}")
        samples[model].append((d,x,y))
    bundle = dict(version="simple-p90-v1/"+month, cutoff=cutoff.isoformat(), features=FEATURES,
                  params=PARAMS, rounds=90, lightgbm=lgb.__version__, models={})
    for model, records in samples.items():
        records.sort(key=lambda r:r[0])
        x = np.vstack([r[1] for r in records])
        y = np.concatenate([r[2] for r in records])
        digest = hashlib.sha256()
        for d, a, b in records:
            digest.update(d.isoformat().encode())
            digest.update(np.column_stack((a,b)).astype("<f8").tobytes())
        estimator = lgb.train(PARAMS,lgb.Dataset(x,label=y-x[:,0]),num_boost_round=90)
        bundle["models"][model] = dict(tree=estimator.model_to_string(), training_sha256=digest.hexdigest(),
             first=str(records[0][0]), last=str(records[-1][0]), days=len(records), hours=len(y))
    append(path,bundle)
    return bundle

