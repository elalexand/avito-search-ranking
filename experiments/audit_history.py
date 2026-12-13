"""Независимая сверка сохранённых исторических признаков с метками прошлых дней."""
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.features import HISTORY_KEYS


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
    print(audit_history(Path(".cache"), Path("reports")).to_string(index=False))
