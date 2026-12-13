"""Проверки принятой конфигурации E12 и полного запуска на искусственных данных."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from make_e12 import WEIGHTS, blend
from ranking.base import DAYS, KEY, TEST
from ranking.pack_submission import pack_submission

ROOT = Path(__file__).resolve().parents[1]


class FinalTests(unittest.TestCase):
    def test_reference(self):
        reports = ROOT / "experiments/reports"
        selection = json.loads((reports / "series_selection.json").read_text())
        audit = json.loads((reports / "series_audit.json").read_text())
        self.assertEqual(selection["selected"], "E12")
        self.assertEqual(selection["config"]["E12"]["weights"], list(WEIGHTS))
        self.assertEqual(audit["sha256"], hashlib.sha256((ROOT / "submission.txt").read_bytes()).hexdigest())

    def test_blend_per_search(self):
        a = pd.DataFrame(dict(search_id=list("aabbc"), item_id=list("12345"), score=[1, 2, 0, 0, 1]))
        b = a.assign(score=[20, 10, -3, 0, 100])
        np.testing.assert_allclose(blend(a, b).score, [.8, -.8, -.9, .9, 0.])
        with self.assertRaises(ValueError):
            blend(a, b.iloc[::-1].reset_index(drop=True))

    def test_pipeline(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            for name, days in (("train", DAYS), ("test", TEST)):
                rows = []
                for day in days:
                    for i in range(240 if name == "train" else 24):
                        row = dict(
                            day=day, search_id=f"{day}-{i//12}", item_id=str(i),
                            query="стол", title=f"стол {i}", location_id=i % 5,
                            pctr=(i % 20) / 100, price=100 + i, category=1 + (i // 12) % 2,
                            item_age_days=i, user_views_7d=2, user_item_views_7d=0,
                            user_logcat_views_7d=2, user_item_hours_since_view=4,
                            user_logcat_hours_since_view=1, price_vs_user_logcat_median_7d=i,
                            user_logcat_median_view_price_7d=120,
                        )
                        if name == "train":
                            row["target"] = int(i % 12 == 0)
                        rows.append(row)
                frame = pd.DataFrame(rows)
                frame.to_csv(data / f"{name}.csv.gz", index=False)
            template = frame[KEY].iloc[::-1].assign(score=0.0)
            template.to_csv(data / "sample_submission.csv", index=False)
            (data / "packed_sample_submission.csv").write_text(pack_submission(template))
            subprocess.run([sys.executable, str(ROOT / "make_e12.py"), "--data", "."],
                           cwd=data, check=True, stdout=subprocess.DEVNULL)
            result = pd.read_csv(data / "output/submission.csv", dtype=dict.fromkeys(KEY, "string"))
            self.assertEqual(result[KEY].values.tolist(), template[KEY].values.tolist())
            self.assertTrue(np.isfinite(result.score).all())
            self.assertEqual((data / "output/submission.txt").read_text(), pack_submission(result))
