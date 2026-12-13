"""Compare two fixed 50/50 blends. CAT_PYTHON optionally selects a CatBoost environment."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from experiments.semantic.experiment import active, fit_model, GRID, predict, QueryMetric
from ranking.features import predictors

CAT_TRAIN = """
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
m = CatBoostRegressor(iterations=350, depth=7, learning_rate=.055, l2_leaf_reg=4,
                      thread_count=4, random_seed=42, loss_function="RMSE",
                      one_hot_max_size=255, verbose=False, allow_writing_files=False)
m.fit(pd.read_pickle('x.pkl'), np.load('y.npy'), cat_features=['category'])
np.save('pred.npy', m.predict(pd.read_pickle('v.pkl'), thread_count=4))
"""


def compare():
    rows = []
    for day in (2, 3, 4):
        root = Path(".cache/semantic")
        tr = pd.concat([active(d, root) for d in range(day-1)], ignore_index=True)
        val = active(day, root)
        base = tr.drop(columns="semantic_cosine")
        cols = [c for c in predictors(base) if c != "location_id"]
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            for frame, name in [(base, "x"), (val, "v")]:
                frame[cols].astype({"category": "int32"}).to_pickle(tmp / (name + ".pkl"))
            m = QueryMetric(base)
            np.save(tmp / "y.npy", m.y / m.ideal[m.group])
            subprocess.run([os.environ.get("CAT_PYTHON", sys.executable), "-c", CAT_TRAIN],
                           cwd=tmp, check=True)
            cat = np.load(tmp / "pred.npy")
        old = predict(fit_model(base, GRID[-1]), val)
        new = predict(fit_model(tr, GRID[-1]), val)
        m = QueryMetric(val)
        a = m.per_search((old + cat) / 2)
        b = m.per_search((new + cat) / 2)
        delta = (b - a).to_numpy()
        rng = np.random.default_rng(42)
        lo, hi = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(1500)], [.025, .975])
        rows.append(dict(day=day, active=len(a), baseline=a.mean(), semantic=b.mean(),
                         delta=delta.mean(), low=lo, high=hi))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("reports/semantic_blend.csv", index=False)


if __name__ == "__main__":
    compare()
