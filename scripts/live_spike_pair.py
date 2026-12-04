"""Append one prospective comparison per daily GPU issue and score whole official delivery days."""

from datetime import date, datetime
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
from scipy.special import expit
from ems.restload import gas_day_keys
from ems.restload_sources import gas_series
from ems.sources import HTTP
from ems.timebase import DAY, HOUR, COPENHAGEN, local_midnight, utcnow
from scripts.chronos_live_archive import ROOT, FX, append, delivery_days, read
from scripts.chronos_live_inputs import official
from scripts import replay_historical_weather_curve as wx

ARCHIVE = ROOT / "spike-pair"
REFERENCE = ROOT / "spike-reference-v1.json"
FEATURES = (
    "recent_peak_eur_mwh",
    "recent_mean_eur_mwh",
    "wind_de_north_ms",
    "wind_ruhr_ms",
    "wind_dk1_ms",
    "temperature_ruhr_c",
    "weekend",
    "de_rest_peak_gw",
    "de_rest_mean_gw",
    "gas_eur_mwh",
)


def paths(kind=None):
    return sorted(ARCHIVE.glob(f"[0-9]*_{kind or '*'}_????-??-??.json.gz"))


def record(kind, day, body):
    if list(ARCHIVE.glob(f"*_{kind}_{day}.json.gz")):
        return
    existing = paths()
    seq = int(existing[-1].name.split("_")[0]) + 1 if existing else 1
    append(
        ARCHIVE / f"{seq:09}_{kind}_{day}.json.gz",
        dict(
            seq=seq,
            kind=kind,
            day=str(day),
            recorded_at=utcnow().isoformat(),
            data=body,
        ),
    )


def gas_quote(now):
    today = now.astimezone(COPENHAGEN).date()
    cache = ROOT / "spike-gas" / f"{today}.json.gz"
    try:
        if not cache.exists():
            url = "https://api.energidataservice.dk/dataset/GasDailyBalancingPrice"
            with HTTP() as http:
                raw = http.get(
                    url,
                    params={
                        "start": str(today - 15 * DAY),
                        "end": str(today + DAY),
                        "limit": 0,
                    },
                ).json()["records"]
            if not raw:
                raise ValueError("Empty gas response")
            append(cache, dict(records=raw, retrieved_at=utcnow().isoformat()))
    except Exception:
        logging.exception("Gas feed unavailable")
    for p in sorted((ROOT / "spike-gas").glob("*.json.gz"), reverse=True):
        item = read(p)
        prices = gas_series(item["records"])
        d, _ = gas_day_keys(now, sorted(prices))
        if d:
            return prices[d], dict(gas_day=str(d), retrieved_at=item["retrieved_at"])
    return None, None


def previous_curve(origin):
    p = ROOT / "issues" / f"{origin}-daily.json.gz"
    return read(p) if p.is_file() else None


def evening_wind_fall(run, stamps, evening, wind):
    """Use the precise weather vintage behind the curve, including its 24-hour comparison."""
    file = ROOT / "ifs" / Path(run["sources"]["ifs"]).name
    if not file.is_file():
        return None
    raw = wx.load_json(file)
    loc = wx.load_run(file, datetime.fromisoformat(run["input_cutoff"]), expected_init=wx.utc(raw["run_utc"]))
    name = wx.WX_NAMES.index("dk1_wind_speed_100m")
    before = [wx.weather_features(loc, stamps[i] - DAY, wx.DELIVERY_HOUR) for i in evening]
    same = [wx.weather_features(loc, stamps[i], wx.DELIVERY_HOUR) for i in evening]
    if any(v is None for v in before + same):
        return None
    if not np.allclose([r[name] for r in same], wind[evening], atol=0.001):
        return None
    return float(np.mean([r[name] for r in before]) - wind[evening].mean())


def build(run, prior, origin, ref, history, gas, gas_source):
    day = origin + 2 * DAY
    start = local_midnight(day)
    sample = run["sample"]
    assert run["slot"] == "daily" and datetime.fromisoformat(run["start"]) == start
    future = sample["future"]
    ix = dict(delivery_days(start))[day]
    stamps = [start + i * HOUR for i in ix]
    evening = [
        i for i, t in enumerate(stamps) if 16 <= t.astimezone(COPENHAGEN).hour <= 22
    ]
    rest = np.array(future["de_regional_rest_gw"][: len(ix)])
    wind = np.array(future["dk1_wind_speed_100m"][: len(ix)])
    ctx = sample["target"]
    recent = [
        v
        for i, v in enumerate(ctx)
        if (start - (len(ctx) - i) * HOUR).astimezone(COPENHAGEN).date() == origin
    ]
    assert (
        len(recent)
        == int((local_midnight(origin + DAY) - local_midnight(origin)) / HOUR)
        and None not in recent
    )

    def avg(k):
        return float(np.mean(future[k][: len(ix)]))

    x = [
        max(recent),
        float(np.mean(recent)),
        avg("de_north_wind_speed_100m"),
        avg("de_ruhr_wind_speed_100m"),
        float(wind.mean()),
        avg("de_ruhr_temperature_2m"),
        float(day.weekday() >= 5),
        float(rest.max()),
        float(rest.mean()),
        gas,
    ]
    threshold = float(np.percentile(history[-365:], 90))
    score = (
        float(
            expit(
                ref["intercept"] + (np.asarray(x, float) - ref["center"]) @ ref["beta"]
            )
        )
        if np.isfinite(np.asarray(x, float)).all()
        else None
    )
    original = score >= threshold if score is not None else None
    fall = evening_wind_fall(run, stamps, evening, wind)
    change = None
    if prior:
        old_start = datetime.fromisoformat(prior["start"])
        assert old_start == local_midnight(day - DAY)
        old_ix = dict(delivery_days(old_start))[day - DAY]
        old = prior["sample"]["future"]["de_regional_rest_gw"]
        change = float(
            max(rest[evening])
            - max(
                old[i]
                for i in old_ix
                if 16 <= (old_start + i * HOUR).astimezone(COPENHAGEN).hour <= 22
            )
        )
    # The audited rule passes a missing filter input; make this fallback explicit.
    gated = (
        original and (fall is None or change is None or fall > 0 or change > 0)
        if original is not None
        else None
    )
    windows = []
    for model, curve in run["models"].items():
        plan = curve["plans"][str(day)]
        t = plan["discharge_start"]
        sell = datetime.fromisoformat(t) if t else None
        pos = stamps.index(sell) if sell else None
        windows.append(
            dict(
                model=model,
                forecast_id=curve["forecast_id"],
                start=t,
                end=(sell + 2 * HOUR).isoformat() if sell else None,
                charge_start=plan["charge_start"],
                expected_ore_kwh=float(np.mean(curve["p50"][pos : pos + 2]) * FX)
                if sell
                else None,
            )
        )
    return dict(
        cycle_id=run["cycle_id"],
        origin=str(origin),
        lead_days=2,
        forecast_created_at=run["created_at"],
        source_cutoff=run["input_cutoff"],
        rules_version="wind-rest-or-v1",
        model_version=ref["version"],
        original=original,
        wind_rest=gated,
        score=score,
        threshold=threshold,
        reference_count=len(history[-365:]),
        wind_fall_ms=fall,
        rest_change_gw=change,
        missing_filter=fall is None or change is None,
        features=dict(zip(FEATURES, x)),
        gas_source=gas_source,
        sources=run["sources"],
        previous_cycle_id=prior["cycle_id"] if prior else None,
        windows=windows,
    )


def evaluate(issue):
    day = date.fromisoformat(issue["day"])
    a = local_midnight(day)
    b = local_midnight(day + DAY)
    raw, prices = official(local_midnight(day - DAY), b)

    def values(first, end):
        return [
            prices.get(("DK1", first + i * HOUR))
            for i in range(int((end - first) / HOUR))
        ]

    previous = values(local_midnight(day - DAY), a)
    actual = values(a, b)
    if None in previous + actual:
        return
    peak = max(actual) * FX
    jump = peak - max(previous) * FX
    windows = {}
    for w in issue["data"]["windows"]:
        mean = None
        if w["start"]:
            i = int((datetime.fromisoformat(w["start"]) - a) / HOUR)
            mean = float(np.mean(actual[i : i + 2]) * FX)
        windows[w["model"]] = mean
    record(
        "score",
        day,
        dict(
            cycle_id=issue["data"]["cycle_id"],
            peak_ore_kwh=peak,
            jump_ore_kwh=jump,
            event=peak >= 300 and jump >= 100,
            high=peak >= 300,
            actual_windows=windows,
            source="Energinet DayAheadPrices",
            price_sha256=hashlib.sha256(
                json.dumps(raw, sort_keys=True).encode()
            ).hexdigest(),
            actual_eur_mwh=actual,
            previous_peak_eur_mwh=max(previous),
        ),
    )


def main():
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    with (ARCHIVE / "archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = utcnow()
        origin = now.astimezone(COPENHAGEN).date()
        day = origin + 2 * DAY
        run = previous_curve(origin)
        if run and not list(ARCHIVE.glob(f"*_issue_{day}.json.gz")):
            ref = json.loads(REFERENCE.read_text())
            hist = ref["history"] + [
                s for p in paths("issue") if (s := read(p)["data"]["score"]) is not None
            ]
            gas, src = gas_quote(now)
            result = build(
                run, previous_curve(origin - DAY), origin, ref, hist, gas, src
            )
            if utcnow().astimezone(COPENHAGEN).date() != origin:
                raise ValueError("Expired decision")
            record("issue", day, result)
        for p in paths("issue"):
            row = read(p)
            ds = row["day"]
            if date.fromisoformat(ds) <= origin + DAY and not list(
                ARCHIVE.glob(f"*_score_{ds}.json.gz")
            ):
                evaluate(row)


if __name__ == "__main__":
    main()
