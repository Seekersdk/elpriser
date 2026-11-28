from datetime import UTC, datetime

import numpy as np
import pytest

from ems.timebase import HOUR
from scripts.compare_wind_regions import POINTS, WIND_REGIONS, archive_features, save_json


def test_geographic_wind_uses_only_published_runs_and_capacity_weights(tmp_path):
    cache = tmp_path / "wind-region-archive"
    cache.mkdir()
    early = datetime(2026, 7, 1, tzinfo=UTC)
    late = early + 12 * HOUR
    target = early + 50 * HOUR
    for issue, base in ((early, 2), (late, 12)):
        save_json(cache / f"{issue:%Y-%m-%dT%H-%M}.json", {
            "issued_at": issue, "points": POINTS, "times": [target.isoformat()],
            "speeds_m_s": {name: [base + i] for i, name in enumerate(POINTS)},
        })
    origins = (early + 7 * HOUR, late + 7 * HOUR, late + 8 * HOUR)
    samples = [(origin.date(), target, (origin,), (), True) for origin in origins]
    weights = dict.fromkeys(POINTS, 1)
    weights[WIND_REGIONS["DK1"][0][-1]] = 8

    matrices, run_count = archive_features(tmp_path, samples, weights)

    land = matrices["DK1"][0]
    assert run_count == 2
    assert np.isnan(land[0]).all()
    assert land[1, :3].tolist() == [2, 3, 4]
    assert land[1, 3] == pytest.approx(((2**3 + 3**3 + 8 * 4**3) / 10) ** (1 / 3))
    assert land[2, :3].tolist() == [12, 13, 14]
