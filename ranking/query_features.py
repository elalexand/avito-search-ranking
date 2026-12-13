"""История точного запроса и BM25 внутри полной выдачи."""
from collections import Counter
from math import log1p

import numpy as np
import pandas as pd

from ranking.features import KEY, TEXT, tokenize

HISTORY = ["query_count_log", "price_vs_query", "age_vs_query",
           "pctr_vs_query", "query_contact_rate"]
LEXICAL = ["bm25", "bm25_pct"]


def search_bm25(query, titles):
    """Одна выдача задаёт коллекцию документов, включая пустые заголовки."""
    terms = sorted(tokenize(query)[1])
    docs = [Counter(tokenize(title)[0]) for title in titles]
    lengths = np.array([doc.total() for doc in docs])
    avg = lengths.mean()
    scores = np.zeros(len(docs), dtype=np.float32)
    if avg == 0:
        return scores
    norm = 1.2 * (0.25 + 0.75 * lengths / avg)
    for term in terms:
        tf = np.array([doc[term] for doc in docs])
        df = np.count_nonzero(tf)
        idf = log1p((len(docs) - df + 0.5) / (df + 0.5))
        scores += idf * tf * 2.2 / (tf + norm)
    return scores


def lexical_features(frame, raw):
    aligned = frame[KEY].merge(raw, on=KEY, how="left", validate="1:1",
                               indicator=True, sort=False)
    if not aligned["_merge"].eq("both").all():
        raise ValueError("Нет текста для части пар search_id, item_id")
    groups = aligned.groupby("search_id", sort=False)
    if groups["query"].nunique(dropna=False).gt(1).any():
        raise ValueError("Несколько запросов в одной выдаче")
    query = aligned["query"].fillna("").to_numpy()
    title = aligned["title"].fillna("").to_numpy()
    scores = np.empty(len(frame), dtype=np.float32)
    for idx in groups.indices.values():
        scores[idx] = search_bm25(query[idx[0]], title[idx])
    frame["bm25"] = scores
    frame["bm25_pct"] = frame.groupby("search_id").bm25.rank(pct=True).astype("float32")
    tokenize.cache_clear()


def query_history(frame, past, day):
    """past содержит все показы прошлых дней train, включая неактивные выдачи."""
    earlier = [data for d, data in past.items() if d < day]
    finished = [data for d, data in past.items() if d <= day - 2]
    keys = frame.query_key
    frame["query_count_log"] = 0.0
    frame[["price_vs_query", "age_vs_query", "pctr_vs_query"]] = np.nan
    if earlier:
        stats = pd.concat(earlier, ignore_index=True).groupby("query_key", sort=False).agg(
            searches=("first", "sum"), price=("log_price", "median"),
            age=("log_item_age_days", "median"), pctr=("pctr", "mean"))
        frame["query_count_log"] = np.log1p(keys.map(stats.searches).fillna(0))
        frame["price_vs_query"] = frame.log_price - keys.map(stats.price)
        frame["age_vs_query"] = frame.log_item_age_days - keys.map(stats.age)
        frame["pctr_vs_query"] = frame.pctr - keys.map(stats.pctr)
    frame["query_contact_rate"] = 0.0005
    if finished:
        contacts = pd.concat([t[["query_key", "contact"]] for t in finished])
        counts = contacts.groupby("query_key", sort=False).contact.agg(["sum", "size"])
        rates = (counts["sum"] + 0.5) / (counts["size"] + 1000)
        frame["query_contact_rate"] = keys.map(rates).fillna(0.0005)
    frame[HISTORY] = frame[HISTORY].astype("float32")


def prepare_extras(data, cache, output, include_test=False):
    output.mkdir(exist_ok=True, parents=True)
    past = {}
    for split in (["train", "test"] if include_test else ["train"]):
        files = sorted(cache.glob(f"{split}-*.pkl"), key=lambda f: int(f.stem.split("-")[1]))
        if not files:
            raise FileNotFoundError(f"Сначала запустите prepare.py для {split}")
        selected = set()
        for path in files:
            full = pd.read_pickle(path)
            if split == "train":
                selected.update(full.loc[full.target.gt(0), "search_id"])
            del full
        columns = KEY + TEXT + ["day"]
        reader = pd.read_csv(data / f"{split}.csv.gz", usecols=columns, chunksize=70000,
                             dtype=dict.fromkeys(KEY + TEXT, "string"))
        chunks = []
        for chunk in reader:
            if split == "train":
                chunk = chunk[chunk.search_id.isin(selected)]
            chunks.append(chunk)
        raw = pd.concat(chunks, ignore_index=True)
        del chunks
        for path in files:
            day = int(path.stem.split("-")[1])
            full = pd.read_pickle(path)
            if split == "train":
                frame = full[full.search_id.isin(selected)].reset_index(drop=True)
                history = full[["query_key", "log_price", "log_item_age_days", "pctr"]].copy()
                history["first"] = ~full.search_id.duplicated()
                history["contact"] = full.target.eq(3)
                past[day] = history
            else:
                frame = full
            del full
            query_history(frame, past, day)
            lexical_features(frame, raw.loc[raw.day.eq(day), KEY + TEXT])
            frame.to_pickle(output / path.name)
            print(split, day, len(frame), "показов", flush=True)
            del frame
        del raw
