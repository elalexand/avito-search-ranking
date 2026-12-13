"""Подготовка по частям, с объединением всех кандидатов выдачи до расчёта рангов."""
import argparse
import gc
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ranking.features import HISTORY_KEYS, KEY, TEXT, group_features, past_features, row_features


def prepare(data, cache, reports):
    cache.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    audits, samples, summaries, days, key_sets = [], [], {}, {}, {}
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp)
        for split in ["train", "test"]:
            missing = None
            total = 0
            numeric_types = pd.read_csv(data / f"{split}.csv.gz", nrows=0).columns
            types = {c: "float32" for c in numeric_types if c not in KEY + TEXT}
            types.update({k: "string" for k in KEY + TEXT})
            types.update(day="int16", category="int32", location_id="float64")
            if split == "train":
                types["target"] = "int8"
            reader = pd.read_csv(data / f"{split}.csv.gz", dtype=types, chunksize=70_000)
            for i, chunk in enumerate(reader):
                total += len(chunk)
                counts = chunk.isna().sum()
                missing = counts if missing is None else missing + counts
                sample = chunk.sample(frac=0.02, random_state=4200 + i).copy()
                sample["split"] = split
                samples.append(sample.drop(columns=KEY + TEXT))
                rows = row_features(chunk)
                for day, part in rows.groupby("day", sort=False):
                    days[split, int(day)] = True
                    part.to_pickle(stage / f"{split}-{day}-{i}.pkl")
            audits.extend({"split": split, "column": c, "missing": int(n),
                           "rows": total, "fraction": n / total} for c, n in missing.items())
            print(split, total, flush=True)
        train_days = sorted(d for s, d in days if s == "train")
        test_days = sorted(d for s, d in days if s == "test")
        if max(train_days) >= min(test_days):
            raise ValueError("Ожидался будущий тестовый период")
        for split, day in sorted(days, key=lambda x: (x[0] != "train", x[1])):
            parts = sorted(stage.glob(f"{split}-{day}-*.pkl"))
            frame = pd.concat([pd.read_pickle(p) for p in parts], ignore_index=True)
            if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
                raise ValueError("Пропуск или дубль ключа")
            frame = group_features(frame)
            ids = set(frame.search_id.unique())
            if ids & key_sets.keys():
                raise ValueError("search_id встречается в разных днях или наборах")
            key_sets.update(dict.fromkeys(ids, (split, day)))
            if frame.groupby("search_id").category.nunique().max() != 1:
                raise ValueError("В выдаче несколько категорий")
            tables = {}
            for key in HISTORY_KEYS:
                eligible = [table[key] for d, table in summaries.items()
                            if d <= min(day, test_days[0]) - 2]
                if eligible:
                    tables[key] = pd.concat(eligible).groupby(level=0, sort=False).sum()
                else:
                    tables[key] = pd.DataFrame(columns=["n", "gain"], dtype=float)
            frame = past_features(frame, tables)
            if split == "train":
                if not frame.target.isin([0, 1, 3]).all():
                    raise ValueError("Неизвестная метка")
                summaries[day] = {key: frame.groupby(key, sort=False).target.agg(
                    n="size", gain="sum") for key in HISTORY_KEYS}
            frame.to_pickle(cache / f"{split}-{day}.pkl")
            print("prepared", split, day, frame.shape, flush=True)
            del tables, frame
            gc.collect()
    pd.DataFrame(audits).to_csv(reports / "missing.csv", index=False)
    pd.concat(samples, ignore_index=True).to_pickle(cache / "eda_sample.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    prepare(args.data, args.cache, args.reports)
