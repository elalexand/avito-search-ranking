"""Быстрые проверки без исходных данных и повторного обучения на полном наборе."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import make_e6_submission as e6


class TestE6(unittest.TestCase):
    def test_gain_uses_mature_labels_and_zero_rows(self):
        past = {}
        for day, targets in enumerate([[3, 0], [1], [3, 3]]):
            data = pd.DataFrame({"query_key": 5, "target": targets})
            past[day] = data.groupby("query_key").target.agg(n="size", gain="sum")
        sample = pd.DataFrame({"query_key": [5, 77]})
        for day, expected in [(0, .02), (1, .02), (2, 3.6/32), (3, 4.6/33), (8, 10.6/35)]:
            e6.add_gain(sample, past, day)
            np.testing.assert_allclose(sample[e6.GAIN], [expected, .02])

    def test_strict_comparison(self):
        ref = e6.REFERENCE
        self.assertFalse(e6.improved(ref, ref))
        self.assertFalse(e6.improved(ref - 1e-6, ref))
        self.assertFalse(e6.improved(np.nan, ref))
        self.assertTrue(e6.improved(ref + 1e-6, ref))

    def test_only_winner_triggers_submission(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "train-0.pkl").touch()
            output = cache / "E6"
            argv = ["make_e6_submission.py", "--data", tmp, "--cache", tmp,
                    "--output", str(output), "--reuse"]
            for delta in (-.001, 0., .001):
                with patch("sys.argv", argv), patch.object(e6, "make_train"), \
                     patch.object(e6, "compare", return_value=(e6.REFERENCE + delta, e6.REFERENCE)), \
                     patch.object(e6, "generate") as generate:
                    e6.main()
                    self.assertEqual(generate.call_count, int(delta > 0))
                    self.assertFalse(output.exists())

    def test_model_features_and_blend(self):
        n = 1000
        ids = np.arange(n)
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(dict(search_id=(ids // 10).astype(str),
                                  item_id=ids.astype(str), day=0, category=1,
                                  target=(ids % 10 == 0).astype(int)))
        for name in sorted(e6.EXTRAS):
            frame[name] = rng.random(n).astype("float32")
        cat, models = e6.fit_e6(frame)
        self.assertEqual([m.params["random_state"] for m in models], [42, 2024, 7])
        test = frame.drop(columns="target").assign(day=8)
        with TemporaryDirectory() as tmp:
            test.to_pickle(Path(tmp) / "test-8.pkl")
            actual = e6.score_test(Path(tmp), cat, models)
        expected = e6.cat_scores(cat, test) / 2 + sum(e6.predict(m, test) for m in models) / 6
        np.testing.assert_allclose(actual.score, expected)
        self.assertTrue(actual[["search_id", "item_id"]].equals(test[["search_id", "item_id"]]))


if __name__ == "__main__":
    unittest.main()
