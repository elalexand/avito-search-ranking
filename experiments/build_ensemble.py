"""Запуск из корня проекта: python -m experiments.build_ensemble --data путь_к_данным."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.features import KEY, predictors
from ranking.pack_submission import align_predictions, pack_submission
from ranking.models import cat_model


def run(data, cache, lgb_csv, output):
    parts, targets = [], []
    for path in sorted(cache.glob("train-*.pkl")):
        frame = pd.read_pickle(path)
        frame = frame[frame.groupby("search_id").target.transform("max") > 0]
        ordered = frame.sort_values(["search_id", "target"], ascending=[True, False])
        position = ordered.groupby("search_id").cumcount() + 1
        gain = (ordered.target / np.log2(position + 1)).where(position <= 10, 0)
        ideal = gain.groupby(ordered.search_id).sum()
        targets.append(frame.target / frame.search_id.map(ideal))
        cols = [c for c in predictors(frame) if c != "location_id"]
        parts.append(frame[cols].astype({"category": "int32"}))
    model = cat_model()
    model.fit(pd.concat(parts), pd.concat(targets), cat_features=["category"])
    del parts, targets
    predictions = []
    for path in sorted(cache.glob("test-*.pkl")):
        frame = pd.read_pickle(path)
        pred = model.predict(frame[cols].astype({"category": "int32"}), thread_count=4)
        predictions.append(frame[KEY].assign(score=pred))
    types = dict.fromkeys(KEY, "string")
    template = pd.read_csv(data / "sample_submission.csv", usecols=KEY, dtype=types)
    cat = align_predictions(template, pd.concat(predictions, ignore_index=True))
    lgb = align_predictions(template, pd.read_csv(lgb_csv, dtype=types, float_precision="round_trip"))
    cat["score"] = (cat.score + lgb.score) / 2
    output.mkdir(exist_ok=True, parents=True)
    cat.to_csv(output / "submission.csv", index=False)
    test_keys = pd.read_csv(data / "test.csv.gz", usecols=KEY, dtype=types)
    (output / "ensemble-top10.txt").write_text(pack_submission(align_predictions(test_keys, cat)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--lightgbm", type=Path, default=Path("ready/submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("ensemble"))
    args = parser.parse_args()
    run(args.data, args.cache, args.lightgbm, args.output)
