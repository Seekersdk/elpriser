from collections import defaultdict
from datetime import datetime, time
from statistics import mean

from .baselines import HYBRID_BASELINE, LEVEL_BASELINE, RECENT_BASELINE, baseline_estimates, level_adjustment, recent_days
from .features import MAX_LEAD, PriceBook
from .timebase import COPENHAGEN, DAY, HOUR, local_hours, local_midnight, utc, utcnow
from .training import GAP_DAYS, TEST_DAYS

LEAD_BANDS = ((1, 48), (49, 96), (97, 168), (169, MAX_LEAD))


def summarise(rows):
    result = {}
    for i, name in enumerate(("baseline", RECENT_BASELINE, LEVEL_BASELINE, HYBRID_BASELINE)):
        def score(group):
            if not group:
                return {"n": 0, "mae": None, "bias": None}
            errors = [row[3 + i] - row[2] for row in group]
            return {"n": len(group), "mae": mean(abs(error) for error in errors), "bias": mean(errors)}

        by_band = {f"{low}-{high}": score([row for row in rows if low <= row[1] <= high])
                   for low, high in LEAD_BANDS}
        grouped = defaultdict(lambda: defaultdict(list))
        for origin, lead, actual, *estimates in rows:
            if lead <= 168:
                day = (origin + lead * HOUR).astimezone(COPENHAGEN).date()
                grouped[origin][day].append((actual, estimates[i]))
        cheapest_hits, expensive_hits = 0, 0
        pairs, correct_pairs, origins = 0, 0.0, 0
        for days in grouped.values():
            complete = [(mean(row[0] for row in values), mean(row[1] for row in values))
                        for day, values in sorted(days.items()) if len(values) == local_hours(day)]
            if len(complete) < 2:
                continue
            origins += 1
            for j, which in enumerate((min, max)):
                truth = which(range(len(complete)), key=lambda index: round(complete[index][0], 8))
                prediction = which(range(len(complete)), key=lambda index: round(complete[index][1], 8))
                cheapest_hits += j == 0 and truth == prediction
                expensive_hits += j == 1 and truth == prediction
            for n, (actual, predicted) in enumerate(complete):
                for other_actual, other_predicted in complete[n + 1:]:
                    if round(actual - other_actual, 8):
                        pairs += 1
                        correct_pairs += .5 if not round(predicted - other_predicted, 8) else (
                            (actual < other_actual) == (predicted < other_predicted)
                        )
        result[name] = {
            **score(rows), "origins": len(grouped), "by_lead_hours": by_band,
            "daily": {"n": origins, "cheapest_hit_rate": cheapest_hits / origins if origins else None,
                      "most_expensive_hit_rate": expensive_hits / origins if origins else None,
                      "rank_accuracy": correct_pairs / pairs if pairs else None, "rank_pairs": pairs},
        }
    return result


def baseline_window(engine, cfg, cutoff):
    day_end = cutoff.astimezone(COPENHAGEN).date() - GAP_DAYS * DAY
    day_start = day_end - TEST_DAYS * DAY
    with engine.connect() as conn:
        book = PriceBook.load(conn, local_midnight(day_start - 35 * DAY), cutoff, utcnow(), ["DK1"])
    rows = []
    for day_offset in range(TEST_DAYS):
        origin = utc(datetime.combine(day_start + day_offset * DAY, time(14), COPENHAGEN))
        days = recent_days(book, origin, cfg.training_price_proxy)
        adjustment = level_adjustment(days)
        for lead in range(1, MAX_LEAD + 1):
            target = origin + lead * HOUR
            if target + HOUR > cutoff or book.has_delivery(target, origin):
                continue
            actual = book.hour("DK1", target, cutoff, cfg.training_price_proxy)
            if actual is None:
                continue
            estimates = baseline_estimates(book, days, adjustment, origin, target, cfg.training_price_proxy)
            if estimates[0] is not None:
                rows.append((origin, lead, actual.eur, *estimates))
    return day_start, day_end, rows


def compare_baselines(engine, cfg, cutoffs):
    results, all_rows = [], []
    for cutoff in sorted(set(cutoffs)):
        start, end, rows = baseline_window(engine, cfg, cutoff)
        if results and start < results[-1]["origin_end_exclusive"]:
            raise ValueError("Use cutoffs at least 21 local days apart")
        results.append({"as_of": cutoff, "origin_start": start, "origin_end_exclusive": end,
                        "scores": summarise(rows)})
        all_rows.extend(rows)
    return {
        "state": "ok" if all_rows else "insufficient_data",
        "availability": "historical_price_proxy" if cfg.training_price_proxy else "first_seen_only",
        "windows": results, "combined": summarise(all_rows),
    }
