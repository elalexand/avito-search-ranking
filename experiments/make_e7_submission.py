"""E5 против E7. Меняются только два признака CatBoost. Отправки на Stepik нет."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.build_ensemble import cat_model
from ranking.features import KEY, TEXT, predictors
from experiments.improve import Variant, paired_interval, train_lgb, training
from experiments.make_e5_submission import DAYS, E5, CSV, TXT as E5_TXT, save_verified, score_test
from ranking.metrics import QueryMetric, sanity_check
from ranking.prepare import prepare
from ranking.query_features import HISTORY, LEXICAL, lexical_features, prepare_extras
from experiments.train import predict

THRESHOLD = 0.300557
TXT = "ensemble-e7-top10.txt"
FORBIDDEN = set(HISTORY) | {"query_past_gain", "query_key_past_gain", "query_key_past_n"}


def load_train(root, days):
    days = tuple(days)
    frame = training(root, days)
    if set(frame.day.unique()) != set(days):
        raise ValueError("Проверьте дни обучающей выборки")
    if E5 != Variant(bm25=True, trees=160, seeds=(42, 2024, 7)):
        raise ValueError("Конфигурация LightGBM в E5 изменилась")
    return frame.drop(columns=list(FORBIDDEN - set(HISTORY)), errors="ignore")


def columns(train, bm25):
    # Базовые признаки E5 сохраняются, включая историю пары запрос–объявление.
    names = [c for c in predictors(train) if c != "location_id" and c not in FORBIDDEN]
    if not set(LEXICAL).issubset(names):
        raise ValueError("Отсутствует BM25 или его процентиль")
    return names if bm25 else [c for c in names if c not in LEXICAL]


def fit_cat(train, bm25):
    names = columns(train, bm25)
    metric = QueryMetric(train)
    if not metric.active.all():
        raise ValueError("Ожидались только полные активные выдачи")
    y = metric.y / metric.ideal[metric.group]
    model = cat_model()
    model.fit(train[names].astype({"category": "int32"}), y, cat_features=["category"])
    if model.feature_names_ != names:
        raise ValueError("Неверный состав признаков CatBoost")
    return model


def fit_lgb(train):
    models = []
    for seed in E5.seeds:
        model = train_lgb(train, E5, seed)
        if model.feature_name() != columns(train, True):
            raise ValueError("Неверный состав признаков LightGBM")
        models.append(model)
        print(f"LightGBM seed={seed} готов", flush=True)
    return models


def evaluate(root, day):
    # Последний день обучения d-2, оставляем сутки на созревание метки.
    train = load_train(root, range(day - 1))
    valid = pd.read_pickle(root / f"train-{day}.pkl")
    if not valid.day.eq(day).all() or valid.search_id.isin(train.search_id).any():
        raise ValueError("Ошибка временного разбиения")
    metric = QueryMetric(valid)
    if not metric.active.all():
        raise ValueError("В проверке есть неактивные выдачи")
    print(f"Проверка на дне {day}, обучение до {day - 2} включительно", flush=True)
    models = fit_lgb(train)
    lgb_pred = np.mean([predict(m, valid) for m in models], axis=0)
    scores = {}
    for name, bm25 in [("E5", False), ("E7", True)]:
        cat = fit_cat(train, bm25)
        x = valid[cat.feature_names_].astype({"category": "int32"})
        cat_pred = cat.predict(x, thread_count=4)
        blend = 0.5 * lgb_pred + 0.5 * cat_pred
        scores[name] = metric.per_search(blend).to_numpy()
        print(f"День {day}  {name}  {scores[name].mean():.10f}", flush=True)
    return scores


def summarize(results, days, label):
    a = np.concatenate([results[d]["E5"] for d in days])
    b = np.concatenate([results[d]["E7"] for d in days])
    low, high = paired_interval([results[d]["E7"] - results[d]["E5"] for d in days])
    return dict(day=label, active=len(a), E5=a.mean(), E7=b.mean(),
                delta_E7_E5=(b - a).mean(), low95=low, high95=high)


def validate(root, reports):
    reports.mkdir(parents=True, exist_ok=True)
    results, rows = {}, []
    for day in (2, 3, 4):
        results[day] = evaluate(root, day)
        rows.append(summarize(results, [day], str(day)))
        if day == 3:
            rows.append(summarize(results, [2, 3], "CV"))
        table = pd.DataFrame(rows)
        table.to_csv(reports / "e7_comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.9f}"), flush=True)
    return rows[-1]


def improved(day4):
    return (day4["day"] == "4" and np.isfinite([day4["E5"], day4["E7"]]).all()
            and day4["E7"] > max(THRESHOLD, day4["E5"]))


def generate(data, cache, root, output):
    print("Порог пройден. Переобучение на днях 0–4", flush=True)
    train = load_train(root, DAYS)
    cat = fit_cat(train, bm25=True)
    models = fit_lgb(train)
    del train
    with TemporaryDirectory(dir=cache) as folder:
        test_root = Path(folder)
        raw = pd.read_csv(data / "test.csv.gz", usecols=KEY + TEXT + ["day"],
                          dtype=dict.fromkeys(KEY + TEXT, "string"))
        for path in sorted(cache.glob("test-*.pkl")):
            day = int(path.stem.split("-")[1])
            frame = pd.read_pickle(path)
            if not frame.day.eq(day).all():
                raise ValueError(f"Смешаны дни в {path.name}")
            lexical_features(frame, raw.loc[raw.day.eq(day), KEY + TEXT])
            frame.to_pickle(test_root / path.name)
            del frame
        del raw
        predictions = score_test(test_root, cat, models)
    output.mkdir(parents=True, exist_ok=True)
    # Упаковщик и независимый декодер из E5 работают во временном каталоге.
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        save_verified(data, stage, predictions)
        (stage / CSV).replace(output / CSV)
        (stage / E5_TXT).replace(output / TXT)
    print("Файл проверен:", output / TXT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--reuse", action="store_true", help="Использовать кэш improve.py")
    args = parser.parse_args()
    sanity_check()
    if not any(args.cache.glob("train-*.pkl")):
        prepare(args.data, args.cache, args.reports / "e7_prepare")
    with TemporaryDirectory(dir=args.cache) as tmp:
        root = args.cache / "improve" if args.reuse else Path(tmp)
        if not args.reuse:
            prepare_extras(args.data, args.cache, root)
        day4 = validate(root, args.reports)
        if improved(day4):
            generate(args.data, args.cache, root, Path("candidates/E7"))
        else:
            print("Порог не пройден. Оставляем E5, файл E7 не создаётся.")


if __name__ == "__main__":
    # Для чтения доверенного кэша NumPy 2 из локального Jupyter с NumPy 1.26.
    if np.__version__.startswith("1."):
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    main()
