"""Полные счётчики и диагностика распределений на детерминированной выборке."""
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.features import HISTORY_KEYS


def audit(cache, reports):
    daily, categories = [], []
    seen_items = {"train": set(), "test": set()}
    for split in seen_items:
        for path in sorted(cache.glob(f"{split}-*.pkl")):
            frame = pd.read_pickle(path)
            seen_items[split].update(frame.item_key.unique())
            g = frame.groupby("search_id", sort=False)
            size = g.size()
            row = dict(split=split, day=int(frame.day.iat[0]), rows=len(frame),
                       searches=len(size), min_size=size.min(), median_size=size.median(),
                       max_size=size.max(), user_history=frame.user_history_present.mean(),
                       repeated_item_view=frame.seen_item.mean(),
                       zero_price=frame.price.eq(0).sum())
            if split == "train":
                row.update({"target_" + str(y): int(frame.target.eq(y).sum())
                            for y in [0, 1, 3]})
                row["active"] = int(g.target.max().gt(0).sum())
            daily.append(row)
            counts = frame.category.value_counts().rename("n").reset_index()
            categories.append(counts.assign(split=split))
    pd.DataFrame(daily).sort_values(["split", "day"]).to_csv(reports / "daily.csv", index=False)
    pd.concat(categories).groupby(["split", "category"]).n.sum().to_csv(reports / "categories.csv")
    overlap = len(seen_items["test"] & seen_items["train"])
    pd.DataFrame([dict(train_items=len(seen_items["train"]), test_items=len(seen_items["test"]),
                       common=overlap)]).to_csv(reports / "overlap.csv", index=False)
    sample = pd.read_pickle(cache / "eda_sample.pkl")
    numeric = ["price", "item_age_days", "pctr", "user_views_7d", "user_item_views_7d",
               "price_vs_user_logcat_median_7d"]
    distribution = sample.groupby("split")[numeric].quantile([0, 0.01, 0.5, 0.99, 1])
    distribution.to_csv(reports / "quantiles.csv")
    train = sample.loc[sample.split.eq("train")]
    corr = train.select_dtypes("number").drop(columns=["category", "location_id", "day"])
    corr.corr(method="spearman").to_csv(reports / "spearman.csv")
    print(pd.DataFrame(daily).to_string(index=False, na_rep="метки недоступны"))


def audit_history(cache, reports):
    probes = {}
    columns = [column for key in HISTORY_KEYS
               for column in (key, key + "_past_n", key + "_past_gain")]
    for path in sorted(cache.glob("*-*.pkl")):
        split, day = path.stem.split("-")
        frame = pd.read_pickle(path)
        probes[split, int(day)] = frame.sample(n=min(1000, len(frame)), random_state=42)[columns]
        del frame

    sample = pd.concat(probes.values())
    labels = {key: [] for key in HISTORY_KEYS}
    for path in sorted(cache.glob("train-*.pkl")):
        frame = pd.read_pickle(path)
        for key in HISTORY_KEYS:
            subset = frame.loc[frame[key].isin(sample[key]), ["day", key, "target"]]
            labels[key].append(subset)
    labels = {k: pd.concat(parts, ignore_index=True) for k, parts in labels.items()}
    train_days = sorted(day for split, day in probes if split == "train")
    test_start = min(day for split, day in probes if split == "test")

    rows = []
    for (split, day), probe in sorted(probes.items(), key=lambda pair: pair[0][1]):
        cutoff = (day if split == "train" else test_start) - 2
        eligible = [d for d in train_days if d <= cutoff]
        for key, events in labels.items():
            past = events.loc[events.day.isin(eligible)].groupby(key).target
            n = probe[key].map(past.size()).fillna(0).to_numpy(dtype=float)
            gain = probe[key].map(past.sum()).fillna(0).to_numpy(dtype=float)
            np.testing.assert_allclose(probe[key + "_past_n"], np.log1p(n), rtol=1e-6)
            np.testing.assert_allclose(probe[key + "_past_gain"], (gain + 0.6) / (n + 30),
                                       rtol=1e-6)
        rows.append(dict(split=split, day=day, label_days=", ".join(map(str, eligible)) or "нет",
                         sampled_rows=len(probe), checks=len(probe) * 2 * len(HISTORY_KEYS)))
    audit = pd.DataFrame(rows)
    audit.to_csv(reports / "history_audit.csv", index=False)
    return audit


if __name__ == "__main__":
    audit(Path(".cache"), Path("reports"))
