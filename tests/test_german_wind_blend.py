import numpy as np

from ems.timebase import DAY, HOUR, utc
from scripts.compare_german_wind_price import adaptive_wind


def test_adaptive_wind_weights_exclude_recent_unreleased_deliveries():
    issue = utc("2026-07-06T12:00Z")

    def sample(origin, target):
        return origin.date(), target, (origin, 1), (), True

    ready_days = [issue - days * DAY for days in range(30, 16, -1)]
    samples = [sample(target - DAY, target) for target in ready_days]
    samples.extend([sample(issue - DAY, issue - HOUR)] * 20)
    samples.append(sample(issue, issue + DAY))
    original = np.zeros(len(samples))
    geographic = np.full(len(samples), 10.0)
    observations = np.asarray([10.0] * len(ready_days) + [0.0] * 20 + [np.nan])

    blended, selected_weights, trained = adaptive_wind(samples, original, geographic, observations)

    assert trained[-1]
    assert selected_weights[-1] == 1.0
    assert blended[-1] == 10.0
