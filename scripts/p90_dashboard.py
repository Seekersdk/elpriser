"""Read-only dashboard projection of the paired D-2 archive on the AI server."""
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

ROOT = Path("live-chronos/p90-shadow-v1")
MODELS = ("chronos-weather", "chronos-de-restload")
BOUNDS = ("raw", "recalibrated")
SCOPES = ("hourly", "discharge_hours", "window")


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def snapshot(root=ROOT):
    if not (root/"issues").is_dir():
        raise FileNotFoundError("P90 archive unavailable")
    # Read scores first: a published score always has an earlier immutable issue.
    scores = tuple(sorted((root/"scores").glob("*.json.gz")))
    issues = tuple(sorted((root/"issues").glob("*.json.gz"), reverse=True))
    return project(issues, scores)


@lru_cache(maxsize=1)
def project(issues, scores):
    fields = ("observations", "expensive", "hits", "false_alarms", "misses")
    totals = {m: {s: {k: Counter(dict.fromkeys(fields, 0)) for k in BOUNDS} for s in SCOPES} for m in MODELS}
    scored = {p.name: p for p in scores}
    days = []
    for path in issues:
        i = read(path)
        outcome = read(scored[path.name]) if path.name in scored else None
        if outcome and (outcome["cycle_id"] != i["cycle_id"] or outcome["day"] != i["day"]):
            raise ValueError("Unmatched P90 score")
        if i["threshold"] != 300 or i["unit"] != "ore/kWh":
            raise ValueError("Unexpected P90 price basis")
        models = {}
        for model in MODELS:
            m = i["models"][model]
            pos = m["discharge_index"]
            actual = outcome["actual_ore_kwh"] if outcome else None
            if outcome:
                o = outcome["models"][model]
                if o["forecast_id"] != m["forecast_id"]:
                    raise ValueError("Unmatched P90 model")
                for k in BOUNDS:
                    for scope in ("hourly", "window"):
                        if o[scope] is not None:
                            totals[model][scope][k].update({f: o[scope][k][f] for f in fields})
                    if pos is not None:
                        counter = totals[model]["discharge_hours"][k]
                        for index in (pos,pos+1):
                            high = actual[index] >= i["threshold"]
                            warn = m[k][index] >= i["threshold"]
                            counter.update(observations=1, expensive=int(high), hits=int(high and warn),
                                           false_alarms=int(warn and not high), misses=int(high and not warn))
            if len(days) < 30:
                models[model] = dict(discharge_start=m["plan"]["discharge_start"],
                    window_mean=m["window_mean"], actual_window=outcome["models"][model]["actual_window"] if outcome else None,
                    hours=[dict(start=t,raw=m["raw"][j],recalibrated=m["recalibrated"][j],
                                actual=actual[j] if actual is not None else None,
                                discharge=pos is not None and j in (pos,pos+1))
                           for j,t in enumerate(i["starts_utc"])])
        if len(days) < 30:
            days.append(dict(day=i["day"],issued_at=i["recorded_at"],scored=outcome is not None,models=models))
    return dict(issued=len(issues),scored=len(scores),threshold_ore_kwh=300,days=days,totals=totals)

