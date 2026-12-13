"""Проверка E0–E5 на фиксированных временных фолдах."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.build_ensemble import cat_model
from experiments.build_ensemble import run as build_ensemble
from ranking.features import KEY, predictors
from ranking.verify import verify
from ranking.metrics import QueryMetric, sanity_check
from ranking.query_features import HISTORY, LEXICAL, prepare_extras, search_bm25, query_history
from ranking.models import SEED, Variant, predict, train_lgb

FOLDS = (2, 3)


def check_extras():
    assert search_bm25("тест", ["тест", "другое"])[0] > 0
    assert not search_bm25("тест", ["", ""]).any()
    sample = pd.DataFrame(dict(query_key=[1, 2], log_price=[5., 2.],
                               log_item_age_days=[3., 1.], pctr=[0.5, 0.4]))
    past = {i: sample.iloc[:1].assign(first=True, contact=(i == 0),
                                     log_price=float(i)) for i in range(4)}
    query_history(sample, past, 2)
    np.testing.assert_allclose(sample.query_count_log, [np.log(3), 0])
    np.testing.assert_allclose(sample.query_contact_rate, [1.5 / 1001, 0.0005])
    assert sample.price_vs_query.iloc[0] == 4.5
    assert pd.isna(sample.price_vs_query.iloc[1])


def training(root, days):
    return pd.concat([pd.read_pickle(root / f"train-{day}.pkl") for day in days],
                     ignore_index=True)


def cat_predict(train, valid):
    columns = [c for c in predictors(train) if c != "location_id"]
    metric = QueryMetric(train)
    target = metric.y / metric.ideal[metric.group]
    model = cat_model()
    model.fit(train[columns].astype({"category": "int32"}), target,
              cat_features=["category"])
    return model.predict(valid[columns].astype({"category": "int32"}), thread_count=4)


def paired_interval(parts):
    rng = np.random.default_rng(SEED)
    sums = np.zeros(5000)
    for diff in parts:
        for start in range(0, len(sums), 50):
            sample = rng.choice(diff, size=(50, len(diff)), replace=True)
            sums[start:start + 50] += sample.sum(axis=1)
    return np.quantile(sums / sum(map(len, parts)), [0.025, 0.975])


def summarize(name, days, results):
    scores = [results[d, name] for d in days]
    changes = [results[d, name] - results[d, "E0"] for d in days]
    low, high = paired_interval(changes) if name != "E0" else (0., 0.)
    return dict(variant=name, day="cv" if len(days) > 1 else str(days[0]),
                active=sum(map(len, scores)), ndcg10=np.concatenate(scores).mean(),
                delta=np.concatenate(changes).mean(), low95=low, high95=high)


def evaluate(root, days, variants, results, cat, timings):
    for day in days:
        train = training(root, range(day - 1))
        valid = pd.read_pickle(root / f"train-{day}.pkl")
        metric = QueryMetric(valid)
        if not metric.active.all():
            raise ValueError("Подготовка должна сохранять полные активные выдачи")
        if day not in cat:
            start = perf_counter()
            cat[day] = cat_predict(Variant().select(train), valid)
            timings.append(dict(day=day, model="CatBoost", seed=SEED,
                                seconds=perf_counter() - start))
        for name, variant in variants.items():
            predictions = []
            for seed in variant.seeds:
                start = perf_counter()
                model = train_lgb(train, variant, seed)
                predictions.append(predict(model, valid))
                timings.append(dict(day=day, model=name, seed=seed,
                                    seconds=perf_counter() - start,
                                    different_scores=int(np.count_nonzero(
                                        predictions[-1] != predictions[0]))))
            avg = np.mean(predictions, axis=0)
            scores = metric.per_search((avg + cat[day]) / 2)
            results[day, name] = scores.to_numpy()
            print(day, name, f"{scores.mean():.8f}", flush=True)
        del train, valid, metric


def choose(variants, results):
    def score(name):
        return np.concatenate([results[d, name] for d in FOLDS]).mean()
    return max(variants, key=score)


def run(root, reports):
    reports.mkdir(exist_ok=True, parents=True)
    variants = {"E0": Variant(), "E1": Variant(history=True),
                "E2": Variant(bm25=True), "E3": Variant(history=True, bm25=True)}
    results, cat, timings = {}, {}, []
    evaluate(root, FOLDS, variants, results, cat, timings)
    reference = reports / "semantic_blend.csv"
    if reference.exists():
        old = pd.read_csv(reference).set_index("day")
        for day in FOLDS:
            np.testing.assert_allclose(results[day, "E0"].mean(),
                                       old.loc[day, "baseline"], atol=1e-7, rtol=0,
                                       err_msg="Проверьте версии библиотек и кэш E0")
    base4 = choose(variants, results)
    variants["E4"] = replace(variants[base4], trees=640)
    evaluate(root, FOLDS, {"E4": variants["E4"]}, results, cat, timings)
    base5 = choose(variants, results)
    variants["E5"] = replace(variants[base5], seeds=(42, 2024, 7))
    evaluate(root, FOLDS, {"E5": variants["E5"]}, results, cat, timings)

    rows = []
    passed = ["E0"]
    for name in variants:
        daily = [summarize(name, [d], results) for d in FOLDS]
        cv = summarize(name, FOLDS, results)
        rows.extend(daily + [cv])
        if (all(r["delta"] > 0 for r in daily) and cv["delta"] >= .001
                and cv["low95"] > 0):
            passed.append(name)
    selected = choose(passed, results)
    decision = dict(selected=selected, eligible=passed, base4=base4, base5=base5,
                    configurations={k: asdict(v) for k, v in variants.items()})
    (reports / "improve.json").write_text(json.dumps(decision, indent=2))
    pd.DataFrame(rows).to_csv(reports / "improve_causal.csv", index=False)
    print("Выбор по CV", selected, flush=True)
    evaluate(root, [4], variants, results, cat, timings)
    rows.extend(summarize(name, [4], results) for name in variants)
    pd.DataFrame(rows).to_csv(reports / "improve_causal.csv", index=False)
    pd.DataFrame(timings).to_csv(reports / "improve_time.csv", index=False)
    return selected, variants[selected]


def candidate(data, cache, root, selected, variant):
    """Собрать отдельный ответ для прошедшего отбор варианта."""
    output = Path("candidates") / selected
    output.mkdir(exist_ok=True, parents=True)
    prepare_extras(data, cache, root, include_test=True)
    train = training(root, range(5))
    models = [train_lgb(train, variant, seed) for seed in variant.seeds]
    del train
    parts = []
    for path in sorted(root.glob("test-*.pkl")):
        test = pd.read_pickle(path)
        scores = np.mean([predict(m, test) for m in models], axis=0)
        parts.append(test[KEY].assign(score=scores))
    csv = output / "lightgbm.csv"
    pd.concat(parts, ignore_index=True).to_csv(csv, index=False)
    build_ensemble(data, cache, csv, output)
    verify(data, output / "submission.csv", output / "ensemble-top10.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--reuse", action="store_true",
                        help="Использовать готовые признаки того же набора и кода")
    args = parser.parse_args()
    sanity_check()
    check_extras()
    root = args.cache / "improve"
    if not args.reuse:
        prepare_extras(args.data, args.cache, root)
    selected, variant = run(root, args.reports)
    if selected != "E0":
        candidate(args.data, args.cache, root, selected, variant)
