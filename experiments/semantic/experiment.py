"""Run from project root. Cache the cosine by key for complete search groups."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ranking.features import KEY
from ranking.metrics import QueryMetric
from experiments.train import fit_model, GRID, predict


def features(data, weights, root, split):
    import torch
    from experiments.semantic.encoder import Encoder
    encoder = Encoder(weights)
    torch.set_num_threads(4)
    cache = Path(".cache")
    chunks = []
    for ch in pd.read_csv(data / f"{split}.csv.gz", usecols=KEY + ["query", "title", "day"],
                          chunksize=80000, dtype={k: "string" for k in KEY}):
        chunks.append(ch)
    raw = pd.concat(chunks, ignore_index=True)
    del chunks
    for day in sorted(raw.day.unique()):
        path = root / f"{split}-{day}.pkl"
        if path.exists():
            continue
        q = raw.loc[raw.day == day].copy()
        if split == "train":
            g = pd.read_pickle(cache / f"train-{day}.pkl")[["search_id", "target"]]
            q = q[q.search_id.isin(g.loc[g.target > 0, "search_id"])]
        strings = pd.concat([q["query"].fillna(""), q["title"].fillna("")], ignore_index=True)
        ids, texts = pd.factorize(strings)
        emb = encoder.encode(texts)
        result = np.empty(len(q), dtype="float32")
        for start in range(0, len(q), 8192):
            j = np.arange(start, min(start+8192, len(q)))
            result[j] = (emb[ids[j]] * emb[ids[len(q)+j]]).sum(axis=1)
        q["semantic_cosine"] = np.where(q["query"].isna() | q["title"].isna(), np.nan, result)
        q[KEY + ["semantic_cosine"]].to_pickle(path)
        print(split, day, len(q), len(texts), flush=True)


def active(day, root):
    scores = pd.read_pickle(root / f"train-{day}.pkl")
    frame = pd.read_pickle(Path(".cache") / f"train-{day}.pkl")
    frame = frame[frame.groupby("search_id").target.transform("max") > 0]
    out = frame.merge(scores, on=KEY, validate="one_to_one", how="left", indicator=True)
    assert out._merge.eq("both").all()
    return out.drop(columns="_merge")


def evaluate(root):
    rows = []
    for day in (2, 3, 4):
        t = pd.concat([active(d, root) for d in range(day-1)], ignore_index=True)
        v = active(day, root)
        metric = QueryMetric(v)
        weak = v.groupby("search_id").token_coverage.max().lt(0.5)
        old = predict(fit_model(t.drop(columns="semantic_cosine"), GRID[-1]), v)
        new = predict(fit_model(t, GRID[-1]), v)
        a, b = metric.per_search(old), metric.per_search(new)
        delta = (b-a).to_numpy()
        rng = np.random.default_rng(42)
        ci = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(1500)], [.025,.975])
        wd = (b-a)[weak].to_numpy()
        wci = np.quantile([rng.choice(wd, len(wd)).mean() for _ in range(1500)], [.025,.975])
        rows.append(dict(day=day, active=len(a), baseline=a.mean(), semantic=b.mean(),
                         delta=delta.mean(), low=ci[0], high=ci[1], weak=int(weak.sum()),
                         weak_baseline=a[weak].mean(), weak_semantic=b[weak].mean(),
                         weak_delta=wd.mean(), weak_low=wci[0], weak_high=wci[1]))
    pd.DataFrame(rows).to_csv("reports/semantic.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    args = p.parse_args()
    root = Path(".cache/semantic")
    root.mkdir(parents=True, exist_ok=True)
    # Isolate the encoder runtime from the LightGBM OpenMP thread pool.
    import multiprocessing as mp
    worker = mp.get_context("spawn").Process(target=features, args=(args.data, args.weights, root, args.split))
    worker.start()
    worker.join()
    if worker.exitcode != 0:
        raise RuntimeError(f"Encoder exited with status {worker.exitcode}")
    if args.split == "train":
        evaluate(root)
