"""Временная CV, независимый день 4 и переобучение выбранной модели."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ranking.metrics import QueryMetric, sanity_check

from ranking.models import GRID, SEED, fit_model, predict


def load_training(cache, days):
    parts = []
    for day in days:
        frame = pd.read_pickle(cache / f"train-{day}.pkl")
        active = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
        parts.append(frame.loc[active].copy())
    return pd.concat(parts, ignore_index=True)


def search(cache, reports):
    records = []
    scores = {}

    def evaluate(config):
        ndcgs, weights = [], []
        for day in [2, 3]:
            start = time.monotonic()
            tr = load_training(cache, range(day - 1))
            model = fit_model(tr, config)
            del tr
            val = pd.read_pickle(cache / f"train-{day}.pkl")
            metric = QueryMetric(val)
            ndcg = metric.mean(predict(model, val))
            ndcgs.append(ndcg)
            weights.append(metric.active.sum())
            records.append(dict(model=config[0], objective=config[1], leaves=config[2],
                                trees=config[3], min_child=config[4], valid_day=day,
                                active=int(metric.active.sum()), ndcg10=ndcg,
                                pctr=metric.mean(val.pctr), dummy=metric.mean(np.zeros(len(val))),
                                seconds=round(time.monotonic() - start, 2)))
            pd.DataFrame(records).to_csv(reports / "trials.csv", index=False)
            print(config[0], day, round(ndcg, 6), flush=True)
            del val, model, metric
            gc.collect()
        scores[config[0]] = np.average(ndcgs, weights=weights)
        return scores[config[0]]

    try:
        import optuna
    except ImportError:
        engine = "Полный перебор"
        for config in GRID:
            evaluate(config)
    else:
        engine = "Optuna GridSampler"
        names = [c[0] for c in GRID]
        configs = {c[0]: c for c in GRID}
        sampler = optuna.samplers.GridSampler({"model": names}, seed=SEED)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(lambda t: evaluate(configs[t.suggest_categorical("model", names)]),
                       n_trials=len(GRID))
    best = max(GRID, key=lambda c: scores[c[0]])
    return best, engine, scores


def audit_holdout(cache, reports, best, best_lambda):
    val = pd.read_pickle(cache / "train-4.pkl")
    tr = load_training(cache, range(3))
    metric = QueryMetric(val)
    model = fit_model(tr, best)
    scores = {"pctr": val.pctr.to_numpy(), "dummy": np.zeros(len(val)),
              "selected": predict(model, val),
              "without_text": predict(fit_model(tr, best, use_text=False), val),
              "without_pctr": predict(fit_model(tr, best, use_pctr=False), val),
              best_lambda[0]: predict(fit_model(tr, best_lambda), val)}
    pd.DataFrame({k: metric.diagnostics(s) for k, s in scores.items()}).T.rename_axis(
        "model").to_csv(reports / "holdout.csv")
    per = val.groupby("search_id", sort=True).agg(
        size=("item_id", "size"), category=("category", "first"),
        max_target=("target", "max"), history=("user_history_present", "max"),
        query_tokens=("query_tokens", "max"))
    for name, s in scores.items():
        per[name] = metric.per_search(s)
    per = per.dropna(subset=["selected"])
    per["delta"] = per.selected - per.pctr
    per["size_bin"] = pd.cut(per["size"], [0, 10, 30, 40, 1000]).astype(str)
    per["query_missing"] = per.query_tokens.eq(0)
    segments = []
    for column in ["size_bin", "max_target", "category", "history", "query_missing"]:
        for key, part in per.groupby(column):
            segments.append(dict(segment=column, value=key, n=len(part),
                                 selected=part.selected.mean(), pctr=part.pctr.mean(),
                                 delta=part.delta.mean()))
    pd.DataFrame(segments).to_csv(reports / "segments.csv", index=False)
    # Линейный gain позволяет разложить ту же NDCG с общим IDCG на два слагаемых.
    contributions = []
    for name in ["pctr", "selected"]:
        top = metric.order(scores[name])[metric.top]
        row_weight = metric.y[top] * metric.discount
        norm = metric.ideal[metric.group[top]]
        for label in (1, 3):
            mask = metric.y[top] == label
            gain = (row_weight[mask] / norm[mask]).sum() / metric.active.sum()
            contributions.append(dict(model=name, target=label, top10=int(mask.sum()),
                                      ndcg_component=gain))
    pd.DataFrame(contributions).to_csv(reports / "gain_by_action.csv", index=False)

    # Случайный порядок даёт каждой позиции средний вес кандидатов выдачи.
    total_gain = np.bincount(metric.group, weights=metric.y)
    discounts = np.cumsum(1 / np.log2(np.arange(2, 12)))
    random_dcg = total_gain / metric.count * discounts[np.minimum(metric.count, 10) - 1]
    expected = pd.Series(random_dcg[metric.active] / metric.ideal[metric.active],
                         index=metric.names[metric.active])
    per["random_expected"] = expected
    group_counts = tr.groupby("search_id", sort=False).size()
    train_sizes = pd.cut(group_counts, [0, 10, 30, 40, np.inf], labels=["1–10", "11–30", "31–40", ">40"])
    bins = pd.cut(per["size"], [0, 10, 30, 40, np.inf], labels=train_sizes.cat.categories)
    lengths = per.groupby(bins, observed=True).agg(
        valid_queries=("size", "size"), mean_candidates=("size", "mean"),
        random_expected=("random_expected", "mean"), pctr=("pctr", "mean"),
        selected=("selected", "mean"), delta=("delta", "mean"))
    lengths["train_queries"] = train_sizes.value_counts()
    lengths["train_share"] = lengths.train_queries / len(group_counts)
    lengths["valid_share"] = lengths.valid_queries / len(per)
    lengths["weighted_delta"] = lengths.valid_share * lengths.delta
    lengths.rename_axis("size_bin").to_csv(reports / "lengths.csv")

    comparisons = []
    for baseline in ["pctr", best_lambda[0], "without_pctr", "without_text"]:
        delta = (per.selected - per[baseline]).to_numpy()
        rng = np.random.default_rng(SEED)
        boot = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(1500)]
        low, high = np.quantile(boot, [0.025, 0.975])
        comparisons.append(dict(baseline=baseline, queries=len(delta), delta=delta.mean(),
                                low95=low, high95=high))
    pairs = pd.DataFrame(comparisons).set_index("baseline")
    pairs.to_csv(reports / "paired.csv")
    summary = {"n": len(per), "zero_ndcg": int(per.selected.eq(0).sum()),
               "improved": int(per.delta.gt(0).sum()), "worse": int(per.delta.lt(0).sum()),
               "delta_ci95": pairs.loc["pctr", ["low95", "high95"]].tolist()}
    # Примеры ошибок: фактическое положение самого ценно́го пропущенного действия.
    examples = []
    for sid in per.nsmallest(5, "delta").index:
        part = val[val.search_id.eq(sid)].copy()
        part["score"] = scores["selected"][part.index]
        part = part.sort_values(["score", "item_id"], ascending=[False, True])
        part["rank_model"] = np.arange(1, len(part) + 1)
        part["rank_pctr"] = part.pctr.rank(ascending=False, method="min")
        examples.append(part.loc[part.target.gt(0), ["search_id", "item_id", "target",
                             "rank_model", "rank_pctr", "pctr", "prefix_coverage",
                             "user_item_views_7d", "price"]])
    pd.concat(examples).to_csv(reports / "errors.csv", index=False)
    importance = pd.DataFrame({"feature": model.feature_name(),
                               "gain": model.feature_importance("gain")})
    importance.sort_values("gain", ascending=False).to_csv(reports / "importance.csv",
                                                           index=False)
    return summary


def train(cache, reports, models):
    sanity_check()
    reports.mkdir(exist_ok=True, parents=True)
    models.mkdir(exist_ok=True, parents=True)
    best, engine, scores = search(cache, reports)
    best_lambda = max((c for c in GRID if c[1] == "lambdarank"), key=lambda c: scores[c[0]])
    holdout = audit_holdout(cache, reports, best, best_lambda)
    metadata = {"seed": SEED, "engine": engine, "cv_scores": scores,
                "config": list(best), "holdout": holdout}
    (reports / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    train_days = sorted(int(p.stem.split("-")[1]) for p in cache.glob("train-*.pkl"))
    final = fit_model(load_training(cache, train_days), best)
    final.save_model(str(models / "ranker.txt"))
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    train(args.cache, args.reports, args.models)
