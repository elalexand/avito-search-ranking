"""Полные счётчики и диагностика распределений на детерминированной выборке."""
from pathlib import Path

import numpy as np
import pandas as pd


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


if __name__ == "__main__":
    audit(Path(".cache"), Path("reports"))
