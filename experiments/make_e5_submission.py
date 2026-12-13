"""Итоговый прогноз E5. Запуск из корня проекта с --data ./data."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from ranking.models import DAYS, E5, cat_model
from ranking.features import KEY, predictors
from experiments.improve import Variant, check_extras, train_lgb, training
from ranking.metrics import QueryMetric, sanity_check
from ranking.pack_submission import align_predictions, pack_submission
from ranking.prepare import prepare
from ranking.query_features import LEXICAL, prepare_extras
from experiments.train import predict
from ranking.verify import verify

CSV = "submission.csv"
TXT = "ensemble-e5-top10.txt"


def load_catboost(train, directory, retrain):
    """Повторно используем веса только при совпадении данных и параметров E0."""
    base = Variant().select(train)
    columns = [c for c in predictors(base) if c != "location_id"]
    x = base[columns].astype({"category": "int32"})
    metric = QueryMetric(base)
    y = metric.y / metric.ideal[metric.group]
    model = cat_model()
    params = json.dumps([columns, model.get_params()], sort_keys=True)
    digest = hashlib.sha256(params.encode())
    digest.update(pd.util.hash_pandas_object(x, index=False).to_numpy().tobytes())
    digest.update(y.tobytes())
    path = directory / f"catboost-{digest.hexdigest()}.cbm"
    if retrain or not path.is_file():
        print("Обучение CatBoost по конфигурации E0", flush=True)
        model.fit(x, y, cat_features=["category"])
        with TemporaryDirectory(dir=directory) as folder:
            temp = Path(folder) / "model.cbm"
            model.save_model(str(temp))
            temp.replace(path)
    restored = CatBoostRegressor()
    restored.load_model(str(path))
    if restored.feature_names_ != columns:
        raise ValueError("Неверный набор признаков CatBoost")
    print("Загружен", path.name, flush=True)
    return restored


def fit_models(root, directory, retrain):
    train = training(root, DAYS)
    if set(train.day.unique()) != set(DAYS):
        raise ValueError("Ожидаются активные выдачи дней 0–4")
    print(f"Train: {len(train):,} показов, {train.search_id.nunique():,} выдач",
          flush=True)
    cat = load_catboost(train, directory, retrain)
    models = []
    for seed in E5.seeds:
        start = perf_counter()
        model = train_lgb(train, E5, seed)
        if not set(LEXICAL).issubset(model.feature_name()):
            raise ValueError("Отсутствует BM25 или его процентиль")
        models.append(model)
        print(f"LightGBM seed={seed}: {perf_counter() - start:.1f} с", flush=True)
    return cat, models


def score_test(root, cat, models):
    parts = []
    for path in sorted(root.glob("test-*.pkl")):
        test = pd.read_pickle(path)
        if "target" in test or test.day.min() < max(DAYS) + 2:
            raise ValueError("Нарушено разделение train и test")
        lgb_score = np.mean([predict(m, test) for m in models], axis=0)
        x = test[cat.feature_names_].astype({"category": "int32"})
        cat_score = cat.predict(x, thread_count=4)
        parts.append(test[KEY].assign(score=0.5 * lgb_score + 0.5 * cat_score))
    return pd.concat(parts, ignore_index=True)


def save_verified(data, output, predictions):
    def keys(filename):
        return pd.read_csv(data / filename, usecols=KEY, dtype=dict.fromkeys(KEY, "string"))

    submission = align_predictions(keys("sample_submission.csv"), predictions)
    candidates = align_predictions(keys("test.csv.gz"), submission)
    with TemporaryDirectory(dir=output) as folder:
        csv, txt = Path(folder) / CSV, Path(folder) / TXT
        submission.to_csv(csv, index=False)
        txt.write_text(pack_submission(candidates), encoding="ascii")
        verify(data, csv, txt)
        csv.replace(output / CSV)
        txt.replace(output / TXT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("candidates/E5"))
    parser.add_argument("--retrain-catboost", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    sanity_check()
    check_extras()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.cache
    if not cache.exists() or not any(cache.glob("train-*.pkl")):
        prepare(args.data, cache, args.output / "reports")
    if {p.name for p in cache.glob("train-*.pkl")} != {f"train-{d}.pkl" for d in DAYS}:
        raise ValueError("Пересоздайте кэш для дней train 0–4 через prepare.py")

    # Сначала дни train, затем test. BM25 считается отдельно в каждом search_id.
    with TemporaryDirectory(dir=cache) as folder:
        root = Path(folder)
        prepare_extras(args.data, cache, root, include_test=True)
        print(f"Подготовка: {perf_counter() - started:.1f} с", flush=True)
        cat, models = fit_models(root, args.output, args.retrain_catboost)
        predictions = score_test(root, cat, models)
    save_verified(args.data, args.output, predictions)
    print(args.output / CSV, args.output / TXT, sep="\n")
    print(f"Всего: {perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()
