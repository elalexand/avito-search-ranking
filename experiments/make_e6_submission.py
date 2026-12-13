"""Сравнить E0, E5 и E6. Файл для Stepik создаётся только при победе E6 на дне 4."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.build_ensemble import cat_model
from ranking.features import predictors
from experiments.improve import Variant, check_extras, paired_interval, train_lgb, training
from experiments.make_e5_submission import CSV, DAYS, E5, TXT as E5_TXT, save_verified, score_test
from ranking.metrics import QueryMetric, sanity_check
from ranking.prepare import prepare
from ranking.query_features import HISTORY, LEXICAL, prepare_extras
from experiments.train import predict

E0 = Variant()
E6 = Variant(history=True, bm25=True, trees=160, seeds=(42, 2024, 7))
GAIN = "query_past_gain"
EXTRAS = set(HISTORY + LEXICAL + [GAIN])
TXT = "ensemble-e6-top10.txt"
CV = (2, 3)
REFERENCE = 0.30055673578073183


def add_gain(frame, summaries, day):
    """По всем показам train до d-2 включительно. Сглаживание как в features.py."""
    eligible = [s for d, s in summaries.items() if d <= day - 2]
    if not eligible:
        frame[GAIN] = np.float32(0.02)
        return
    table = pd.concat(eligible).groupby(level=0, sort=False).sum()
    gain = (table["gain"] + 30 * 0.02) / (table["n"] + 30)
    frame[GAIN] = frame.query_key.map(gain).fillna(0.02).astype("float32")


def make_train(cache, extras, root):
    summaries = {}
    for day in DAYS:
        file = f"train-{day}.pkl"
        frame = pd.read_pickle(extras / file)
        full = pd.read_pickle(cache / file)
        active = full.groupby("search_id", sort=False).target.transform("max").gt(0)
        keys = ["search_id", "item_id", "query_key", "target"]
        if not frame[keys].equals(full.loc[active, keys].reset_index(drop=True)):
            raise ValueError(f"Исходные данные и признаки не совпадают за день {day}")
        if not frame.day.eq(day).all() or not full.day.eq(day).all():
            raise ValueError(f"Смешаны дни в {file}")
        add_gain(frame, summaries, day)
        frame.to_pickle(root / file)
        summaries[day] = full.groupby("query_key", sort=False).target.agg(n="size", gain="sum")
        del frame, full
    return summaries


def fit_cat(train):
    cols = [c for c in predictors(train) if c != "location_id"]
    metric = QueryMetric(train)
    target = metric.y / metric.ideal[metric.group]
    model = cat_model()
    model.fit(train[cols].astype({"category": "int32"}), target, cat_features=["category"])
    return model


def cat_scores(model, valid):
    x = valid[model.feature_names_].astype({"category": "int32"})
    return model.predict(x, thread_count=4)


def fit_e6(train):
    cat = fit_cat(train)
    models = [train_lgb(train, E6, seed) for seed in E6.seeds]
    for columns in [cat.feature_names_] + [m.feature_name() for m in models]:
        if not EXTRAS.issubset(columns):
            raise ValueError(f"В E6 отсутствуют признаки {EXTRAS.difference(columns)}")
    return cat, models


def evaluate(root, day):
    # E0/E5 не должны видеть новый gain. Их CatBoost идентичен.
    train = training(root, range(day - 1))
    valid = pd.read_pickle(root / f"train-{day}.pkl")
    metric = QueryMetric(valid)
    if not metric.active.all() or train.day.max() > day - 2:
        raise ValueError("Нарушено временное разбиение или состав выдач")
    base = train.drop(columns=[GAIN])
    cat_base = cat_scores(fit_cat(E0.select(base)), valid)
    result = {}
    for name, variant in (("E0", E0), ("E5", E5), ("E6", E6)):
        if name == "E6":
            cat, models = fit_e6(train)
            cat_pred = cat_scores(cat, valid)
        else:
            models = [train_lgb(base, variant, seed) for seed in variant.seeds]
            cat_pred = cat_base
        lgb_pred = np.mean([predict(m, valid) for m in models], axis=0)
        result[name] = metric.per_search(0.5 * lgb_pred + 0.5 * cat_pred).to_numpy()
        print(f"День {day}  {name}  {result[name].mean():.10f}", flush=True)
    return result


def compare(root, reports):
    reports.mkdir(parents=True, exist_ok=True)
    results = {}
    rows = []
    for label, days in [("2", (2,)), ("3", (3,)), ("CV", CV), ("4", (4,))]:
        if len(days) == 1:
            results[days[0]] = evaluate(root, days[0])
        scores = {name: np.concatenate([results[d][name] for d in days])
                  for name in ("E0", "E5", "E6")}
        changes = [results[d]["E6"] - results[d]["E5"] for d in days]
        low, high = paired_interval(changes)
        rows.append(dict(day=label, active=len(scores["E5"]),
                         **{k: v.mean() for k, v in scores.items()},
                         delta_E6_E5=np.concatenate(changes).mean(), low95=low, high95=high))
        table = pd.DataFrame(rows)
        table.to_csv(reports / "e6_comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.9f}"), flush=True)
    return rows[-1]["E6"], rows[-1]["E5"]


def improved(e6, e5):
    # Используем точную метрику E5 из improve_causal.csv, а не округление для печати.
    return bool(np.isfinite([e6, e5]).all() and e6 > max(e5, REFERENCE))


def generate(data, cache, root, summaries, output):
    print("E6 выиграл на дне 4. Обучение на днях 0–4", flush=True)
    cat, models = fit_e6(training(root, DAYS))
    with TemporaryDirectory(dir=cache) as folder:
        test_root = Path(folder)
        prepare_extras(data, cache, test_root, include_test=True)
        for path in sorted(test_root.glob("test-*.pkl")):
            test = pd.read_pickle(path)
            day = int(path.stem.split("-")[1])
            if not test.day.eq(day).all() or day < max(DAYS) + 2:
                raise ValueError("Нарушено разделение train и test")
            add_gain(test, summaries, day)
            test.to_pickle(path)
        predictions = score_test(test_root, cat, models)
    # Переиспользуем проверку E5 в изолированной папке. Файлы E5 не меняются.
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        save_verified(data, stage, predictions)
        (stage / CSV).replace(output / CSV)
        (stage / E5_TXT).replace(output / TXT)
    print("Проверено:", output / TXT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, default=Path("candidates/E6"))
    parser.add_argument("--reuse", action="store_true", help="Использовать кэш improve.py")
    args = parser.parse_args()
    sanity_check()
    check_extras()
    if not any(args.cache.glob("train-*.pkl")):
        prepare(args.data, args.cache, args.reports / "e6_prepare")
    with TemporaryDirectory(dir=args.cache) as tmp:
        root = Path(tmp)
        extras = args.cache / "improve" if args.reuse else root
        if not args.reuse:
            prepare_extras(args.data, args.cache, root)
        summaries = make_train(args.cache, extras, root)
        e6, e5 = compare(root, args.reports)
        if improved(e6, e5):
            generate(args.data, args.cache, root, summaries, args.output)
        else:
            print("E6 не улучшил E5 на дне 4. Файл для Stepik не создаётся.")


if __name__ == "__main__":
    # Локальный Jupyter использует NumPy 1.26, кэш проекта записан в NumPy 2.
    # Совместимость имён при чтении pickle только в процессе этого скрипта.
    if np.__version__.startswith("1."):
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    main()
