"""Check a running Compose deployment after the worker has imported real market data."""

from argparse import ArgumentParser
from datetime import datetime, UTC, timedelta
import json
from pathlib import Path
import sys
from time import monotonic, sleep

from dotenv import dotenv_values
import httpx


def main():
    parser = ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--wait", type=int, default=300)
    parser.add_argument("--require-lightgbm", action="store_true")
    args = parser.parse_args()
    cfg = dotenv_values(args.env_file)
    end = monotonic() + args.wait
    auth = (cfg.get("DASHBOARD_USER") or "ems", cfg["DASHBOARD_PASSWORD"])
    last = "No response from deployment"
    with httpx.Client(base_url=args.url, auth=auth, timeout=20) as client:
        while monotonic() < end:
            try:
                status = client.get("/api/v1/health").raise_for_status().json()
                now = datetime.now(UTC)
                actual = client.get("/api/v1/prices/actual", params={
                    "start": (now - timedelta(days=2)).isoformat(),
                    "end": (now + timedelta(days=2)).isoformat(),
                }).raise_for_status().json()["rows"]
                run = client.get("/api/v1/forecast").raise_for_status().json()
                models = client.get("/api/v1/models").raise_for_status().json()["rows"]
                assert status["worker"] == "online"
                assert len(actual) >= 190 and all(r["source"] == "eds:DayAheadPrices" for r in actual)
                assert {r["resolution_minutes"] for r in actual} == {15}
                assert any(p["status"] == "official" for p in run["points"])
                after = [p for p in run["points"] if p["hours_after_official"] >= 0]
                assert len(after) == 168 and all(p["status"] == "predicted" for p in after)
                assert client.get("/").raise_for_status().text.count("EMS") >= 2
                if args.require_lightgbm:
                    ml = client.get("/api/v1/forecast", params={"model": "lightgbm"}).raise_for_status().json()
                    ml_model = next((m for m in models if m["version"] == ml["model_version"]), None)
                    assert ml_model and ml_model["evaluation"]["n"] > 0
                    assert ml_model["evaluation"]["interval_release"]
                    for point in (p for p in ml["points"] if p["status"] == "predicted"):
                        if point["p10"] is not None:
                            assert point["p10"] <= point["p50"] <= point["p90"]
                            assert .70 <= point["quality"]["interval_holdout_coverage"] <= .90
                        else:
                            assert point["quality"]["interval"] in {"failed_holdout_coverage", "unavailable"}
                print(json.dumps({"native_rows": len(actual), "official_hours": sum(
                    p["status"] == "official" for p in run["points"]
                ), "predicted_hours_after_anchor": len(after), "champion": run["model_id"],
                    "forecast_id": run["id"], "models": [
                        {k: m[k] for k in ("model_id", "version", "evaluation")} for m in models
                    ]}, ensure_ascii=False))
                return
            except (AssertionError, httpx.HTTPError) as exc:
                last = str(exc) or "Initial data, model training or forecast is pending"
                sleep(5)
    sys.exit(last)


if __name__ == "__main__":
    main()
