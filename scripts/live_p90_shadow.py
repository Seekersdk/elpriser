"""Prospective paired upper bounds for the original DK1 D-2 battery plan."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import logging
from pathlib import Path
from statistics import mean

import lightgbm as lgb
import numpy as np

from ems.timebase import COPENHAGEN, DAY, HOUR, local_midnight, utcnow
from scripts.chronos_live_archive import ROOT, FX, append, delivery_days, read
from scripts.chronos_live_inputs import price_hours
from scripts.live_p90_calibration import LIMIT, MODELS, SHADOW, calibration, features

BOUNDS = ("raw", "recalibrated")


def issue_record(run, bundle, now):
    created = datetime.fromisoformat(run["created_at"])
    origin = created.astimezone(COPENHAGEN).date()
    day = origin + 2*DAY
    start = datetime.fromisoformat(run["start"])
    if (created > now or now.astimezone(COPENHAGEN).date() != origin
            or start != local_midnight(day) or run["area"] != "DK1" or run["slot"] != "daily"
            or run["prices_unit"] != "EUR/MWh" or run["resolution_minutes"] != 60):
        raise ValueError("Not a prospective DK1 D-2 daily forecast")
    ix = dict(delivery_days(start))[day]
    times = [start+i*HOUR for i in ix]
    result = dict(day=str(day), cycle_id=run["cycle_id"], source_created_at=run["created_at"],
                  source_cutoff=run["input_cutoff"], recorded_at=now.isoformat(), lead_days=2,
                  source_revision=run["revision"], calibration=bundle["version"], area="DK1",
                  unit="ore/kWh", threshold=LIMIT, starts_utc=[t.isoformat() for t in times],
                  resolution_minutes=60, end_utc=(times[-1]+HOUR).isoformat(), models={})
    for model in MODELS:
        curve = run["models"][model]
        raw = np.asarray(curve["p90"])[ix]*FX
        median = np.asarray(curve["p50"])[ix]*FX
        fit = bundle["models"][model]
        tree = lgb.Booster(model_str=fit["tree"])
        revised = np.maximum(median, raw+tree.predict(features(times,raw,median),num_threads=2))
        if not np.isfinite(revised).all():
            raise ValueError("Invalid calibrated bound")
        plan = curve["plans"][str(day)]
        pos = times.index(datetime.fromisoformat(plan["discharge_start"])) if plan["discharge_start"] else None
        values = {"raw":raw.tolist(), "recalibrated":revised.tolist()}
        window = None
        if pos is not None:
            if pos+2>len(times):
                raise ValueError("Discharge window extends outside delivery day")
            window = {k:mean(v[pos:pos+2]) for k,v in values.items()}
        result["models"][model] = dict(forecast_id=curve["forecast_id"],plan=plan,
            training_sha256=fit["training_sha256"],median=median.tolist(),**values,
            hourly_alerts={k:[a>=LIMIT for a in v] for k,v in values.items()},
            discharge_index=pos,window_mean=window,
            window_alerts={k:v>=LIMIT for k,v in window.items()} if window else None)
    return result


def compare(actual, upper, threshold):
    return dict(observations=len(actual), expensive=sum(v>=threshold for v in actual),
                hits=sum(v>=threshold and q>=threshold for v,q in zip(actual,upper,strict=True)),
                false_alarms=sum(v<threshold and q>=threshold for v,q in zip(actual,upper,strict=True)),
                misses=sum(v>=threshold and q<threshold for v,q in zip(actual,upper,strict=True)),
                covered=sum(v<=q for v,q in zip(actual,upper,strict=True)))


def score_record(issue, official, now):
    if (official["day"]!=issue["day"] or official["cycle_id"]!=issue["cycle_id"]
            or official["slot"]!="daily" or official["source"]!="Energinet DayAheadPrices"
            or datetime.fromisoformat(official["scored_at"]) > now
            or datetime.fromisoformat(official["scored_at"]) <= datetime.fromisoformat(issue["recorded_at"])):
        raise ValueError("Official score does not follow the prospective issue")
    times = [datetime.fromisoformat(t) for t in issue["starts_utc"]]
    quarters = official["official_quarters"]
    prices = price_hours(quarters)
    actual = [prices["DK1",t]*FX for t in times]
    if not np.allclose(actual,np.asarray(official["actual_eur_mwh"])*FX,rtol=0,atol=1e-7):
        raise ValueError("Official quarters and hourly prices disagree")
    out = dict(cycle_id=issue["cycle_id"],day=issue["day"],recorded_at=now.isoformat(),
               source=official["source"],source_scored_at=official["scored_at"],
               official_sha256=hashlib.sha256(json.dumps(quarters,sort_keys=True).encode()).hexdigest(),
               actual_ore_kwh=actual,calibration=issue["calibration"],models={})
    for model,m in issue["models"].items():
        pos=m["discharge_index"]
        realized=mean(actual[pos:pos+2]) if pos is not None else None
        out["models"][model]=dict(forecast_id=m["forecast_id"],actual_window=realized,
            hourly={k:compare(actual,m[k],issue["threshold"]) for k in BOUNDS},
            window={k:compare([realized],[m["window_mean"][k]],issue["threshold"]) for k in BOUNDS}
                    if realized is not None else None)
    return out


def tick():
    now=utcnow()
    origin=now.astimezone(COPENHAGEN).date()
    day=origin+2*DAY
    source=ROOT/"issues"/f"{origin}-daily.json.gz"
    dest=SHADOW/"issues"/f"{day}.json.gz"
    failures=[]
    if source.exists() and not dest.exists():
        try:
            if (ROOT/"scores"/f"{origin}-daily"/dest.name).exists():
                raise ValueError("Day already scored before shadow enrollment")
            run=read(source)
            bundle=calibration(day)
            record=issue_record(run,bundle,utcnow())
            if record["day"]!=str(day):
                raise ValueError("Origin filename and forecast timestamp disagree")
            append(dest,record)
            print("Issued",day,record["cycle_id"],flush=True)
        except Exception as exc:
            logging.exception("Could not archive %s",day)
            failures.append(exc)
    for p in sorted((SHADOW/"issues").glob("*.json.gz")):
        target=SHADOW/"scores"/p.name
        if target.exists():
            continue
        try:
            issue=read(p)
            origin=datetime.fromisoformat(issue["source_created_at"]).astimezone(COPENHAGEN).date()
            src=ROOT/"scores"/f"{origin}-daily"/p.name
            if src.exists():
                append(target,score_record(issue,read(src),utcnow()))
                print("Scored",issue["day"],flush=True)
        except Exception as exc:
            logging.exception("Could not score %s",p.name)
            failures.append(exc)
    if failures:
        raise RuntimeError(f"{len(failures)} archive operation(s) failed") from failures[0]


def report():
    issues=sorted((SHADOW/"issues").glob("*.json.gz"))
    scores=sorted((SHADOW/"scores").glob("*.json.gz"))
    totals={model:{scope:{k:compare([],[],LIMIT) for k in BOUNDS}
                   for scope in ("hourly","window")} for model in MODELS}
    for path in scores:
        for model,m in read(path)["models"].items():
            for scope in ("hourly","window"):
                for k,counts in (m[scope] or {}).items():
                    for field,value in counts.items():
                        totals[model][scope][k][field]+=value
    for model in totals.values():
        for scope in model.values():
            for counts in scope.values():
                alarms=counts["hits"]+counts["false_alarms"]
                counts["false_fraction_of_alerts"]=counts["false_alarms"]/alarms if alarms else None
    latest=None
    if issues:
        i=read(issues[-1])
        latest=dict(day=i["day"],recorded_at=i["recorded_at"],unit=i["unit"],models={
            m:{k:r[k] for k in ("forecast_id","plan","window_mean","window_alerts")} for m,r in i["models"].items()})
    return dict(issued=len(issues),scored=len(scores),pending=len(issues)-len(scores),threshold_ore_kwh=LIMIT,
                latest=latest,totals=totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["tick","status"])
    if parser.parse_args().command=="status":
        print(json.dumps(report(),indent=2))
    else:
        SHADOW.mkdir(parents=True,exist_ok=True)
        with (SHADOW/"worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            tick()

