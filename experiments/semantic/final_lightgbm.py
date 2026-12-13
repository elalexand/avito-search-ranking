"""Fit the semantic branch on train and calculate LightGBM scores for the blend."""
from pathlib import Path
import pandas as pd
from experiments.semantic.experiment import active, fit_model, GRID, predict
from ranking.features import KEY


if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    Path("semantic").mkdir(exist_ok=True)
    root = Path(".cache/semantic")
    tr = pd.concat([active(i, root) for i in range(5)], ignore_index=True)
    model = fit_model(tr, GRID[-1])
    del tr
    model.save_model("models/semantic_lgb.txt")
    parts = []
    for path in sorted(root.glob("test-*.pkl")):
        frame = pd.read_pickle(Path(".cache") / path.name)
        scores = pd.read_pickle(path)
        frame = frame.merge(scores, on=KEY, how="left", validate="one_to_one", indicator=True)
        assert frame._merge.eq("both").all()
        parts.append(frame[KEY].assign(score=predict(model, frame)))
    pd.concat(parts, ignore_index=True).to_csv("semantic/lightgbm.csv", index=False)
