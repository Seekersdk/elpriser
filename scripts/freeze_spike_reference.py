"""Freeze the audited DK1 logistic replay in the research checkout on the AI host."""

import json
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scripts.filter_spike_alerts import asof
from scripts.joint_market_replay import FIRST_CAL, FX, de, fit_logistic, load_days, read


def main():
    rows = asof(load_days(), False)
    peaks = {d: p for d, _, _, p in rows}
    rows = [r for r in rows if r[0] - de.DAY in peaks]
    train = [r for r in rows if r[0] < FIRST_CAL - 7 * de.DAY]
    x = np.array([r[2] for r in train], float)
    labels = np.array(
        [p >= 300 and p - peaks[d - de.DAY] >= 100 for d, _, _, p in train], int
    )
    model = fit_logistic(x, labels)
    center = np.nanmedian(x, axis=0)
    intercept = logit(model(center[None, :]))[0]
    beta = logit(model(center + np.eye(len(center)))) - intercept
    ref = {
        r["day"]: r
        for r in read(Path("joint-market-replay-v1/test-alerts.json.gz"))
        if r["model"] == "previous_logistic"
    }
    for d, _, v, _ in rows:
        if str(d) in ref:
            np.testing.assert_allclose(
                expit(intercept + (np.asarray(v) - center) @ beta),
                ref[str(d)]["score"],
                atol=1e-8,
                rtol=0,
            )
    assert len(ref) == 365
    out = Path("live-chronos/spike-reference-v1.json")
    value = json.dumps(
        dict(
            version="dk1-logistic-d2-v1",
            center=center.tolist(),
            beta=beta.tolist(),
            intercept=float(intercept),
            history=[ref[d]["score"] for d in sorted(ref)],
            history_end=max(ref),
        ),
        allow_nan=False,
    )
    if out.exists():
        if out.read_text() != value:
            raise ValueError("Frozen reference differs")
    else:
        with out.open("x") as f:
            f.write(value)
    print("Validated 365 reference scores")


if __name__ == "__main__":
    main()
