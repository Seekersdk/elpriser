"""Run in the AI archive environment (the historical verification uses real archived data)."""
from datetime import datetime
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if importlib.util.find_spec("scripts.chronos_live_archive") is None:
    raise unittest.SkipTest("The Chronos worker and its replay archive live on the AI VM")

from ems.timebase import DAY, HOUR, local_midnight
from scripts import live_p90_calibration as cal
from scripts import live_p90_shadow as worker
from scripts.chronos_live_archive import append, read


class LiveP90Tests(unittest.TestCase):
    def test_calendar_features_on_clock_changes(self):
        from datetime import date
        for day,n in [(date(2026,3,29),23),(date(2026,10,25),25)]:
            first=local_midnight(day)
            self.assertEqual(local_midnight(day+DAY)-first,n*HOUR)
            x=cal.features([first+i*HOUR for i in range(n)],[100]*n,[50]*n)
            self.assertEqual(sum(x[:,2]==2),n-23)

    def test_threshold_and_false_alarm(self):
        r=worker.compare([299,300,450],[301,300,100],300)
        self.assertEqual((r["hits"],r["false_alarms"],r["misses"]),(1,1,1))

    @unittest.skipUnless((worker.ROOT/"issues/2026-12-05-daily.json.gz").exists(),
                         "Requires real D-2 study archive on the AI VM")
    def test_real_issue_scoring_and_idempotence_in_isolation(self):
        # The frozen December fit and published prices reproduce the previous independent research run.
        parent=worker.ROOT
        run=read(parent/"issues/2026-12-05-daily.json.gz")
        day=datetime.fromisoformat(run["start"]).astimezone(worker.COPENHAGEN).date()
        official=read(parent/"scores/2026-12-05-daily/2026-12-07.json.gz")
        created=datetime.fromisoformat(run["created_at"])
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"source"
            archive=Path(tmp)/"shadow"
            append(src/"issues/2026-12-05-daily.json.gz",run)
            append(src/"scores/2026-12-05-daily/2026-12-07.json.gz",official)
            with patch.object(cal,"SHADOW",archive),patch.object(worker,"SHADOW",archive),patch.object(worker,"ROOT",src):
                with patch.object(worker,"utcnow",return_value=created):
                    # Official parent score appears on the following day.
                    scorefile=src/"scores/2026-12-05-daily/2026-12-07.json.gz"
                    hidden=scorefile.with_suffix(".later")
                    scorefile.rename(hidden)
                    worker.tick()
                    worker.tick()
                    self.assertEqual(worker.report()["scored"],0)
                    hidden.rename(scorefile)
                path=archive/"issues/2026-12-07.json.gz"
                digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
                before=digest(path)
                issue=read(path)
                for model,expected in zip(cal.MODELS,[507.25,482.10],strict=True):
                    m=issue["models"][model]
                    self.assertEqual(m["plan"],run["models"][model]["plans"][str(day)])
                    self.assertEqual(m["forecast_id"],run["models"][model]["forecast_id"])
                    self.assertAlmostEqual(m["window_mean"]["recalibrated"],expected,places=1)
                with patch.object(worker,"utcnow",return_value=datetime.fromisoformat(official["scored_at"])):
                    worker.tick()
                    score=archive/"scores/2026-12-07.json.gz"
                    score_hash=digest(score)
                    worker.tick()
                    self.assertEqual(digest(score),score_hash)
                    self.assertEqual(digest(path),before)
                    self.assertEqual(worker.report()["scored"],1)
                for m in read(score)["models"].values():
                    self.assertAlmostEqual(m["actual_window"],473.2156,places=3)
                with self.assertRaises((ValueError, KeyError)):
                    worker.score_record(issue,dict(official,official_quarters=official["official_quarters"][1:]),datetime.fromisoformat(official["scored_at"]))
                with self.assertRaises(ValueError):
                    worker.score_record(issue,dict(official,cycle_id="other"),created)
                bundle=cal.calibration(day)
                with self.assertRaises(ValueError):
                    worker.issue_record(run,bundle,created+DAY)


if __name__=="__main__":
    unittest.main()

