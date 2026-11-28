from ems.timebase import DAY, HOUR, utc
from scripts.compare_wind_disagreement import calibrate_november, classify_gap, disagreement_thresholds


def test_disagreement_thresholds_use_only_prior_issues_in_the_same_stratum():
    cutoff = utc("2026-11-11T13:00Z").date()
    earlier = cutoff - DAY
    features = [(earlier, 0, False, value) for value in range(100)]
    features += [(cutoff, 0, False, 10000)] * 100
    features += [(earlier, 0, True, value) for value in range(200, 300)]

    thresholds = disagreement_thresholds(cutoff, features)

    assert thresholds[(0, False)] == (24.75, 74.25)
    assert thresholds[(0, True)] == (224.75, 274.25)
    assert classify_gap(80, thresholds[(0, False)]) == "high"
    assert classify_gap(80, thresholds[(0, True)]) == "low"


def test_interval_calibration_excludes_price_errors_from_unreleased_deliveries():
    cutoff = utc("2026-11-11T13:00Z")

    def record(target, error):
        return {"target": target, "band": 0, "gap_level": "high", "error": error}

    history = [record(cutoff - (i + 3) * DAY, 10) for i in range(14)]
    history += [record(cutoff - HOUR, 1000)] * 50
    result = calibrate_november(history, [record(cutoff + DAY, 10)], cutoff)

    assert result["eligible_history_hours"] == 14
    assert result["scores"]["lead_only"]["coverage"] == 1
    assert result["scores"]["lead_and_disagreement"]["mean_width_eur_mwh"] == 0
