"""Полный скоринг и проверка соответствия ключей шаблону перед упаковкой."""
import argparse
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from ranking.features import KEY
from ranking.pack_submission import align_predictions
from experiments.train import predict


def make_submission(data, cache, model_path, output):
    model = lgb.Booster(model_file=str(model_path))
    predictions = []
    for path in sorted(cache.glob("test-*.pkl")):
        frame = pd.read_pickle(path)
        part = frame[KEY].copy()
        part["score"] = predict(model, frame)
        predictions.append(part)
    template = pd.read_csv(data / "sample_submission.csv", usecols=KEY,
                           dtype={c: "string" for c in KEY}, keep_default_na=False)
    scores = pd.concat(predictions, ignore_index=True)
    aligned = align_predictions(template, scores)
    aligned.to_csv(output, index=False)
    print(f"Готово: {len(aligned):,} пар, {aligned.search_id.nunique():,} выдач.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--model", type=Path, default=Path("models/ranker.txt"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    make_submission(args.data, args.cache, args.model, args.output)
