"""Разбор текстов порциями, E8 без использования target."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ranking.base import CACHE, WORK, DAYS, TEST, read, KEY
from ranking.features import TEXT, tokenize, key_hash
from ranking.query_features import lexical_features

ALL = tuple(DAYS) + TEST
VALUES = ["log_price", "log_item_age_days", "pctr"]

def raw_days(data):
    WORK.mkdir(exist_ok=True, parents=True)
    parts = WORK/"pieces"
    parts.mkdir(exist_ok=True)
    for split,days in (("train",DAYS), ("test",TEST)):
        if all((WORK/f"raw-{d}.pkl").exists() for d in days):
            continue
        files = {d:[] for d in days}
        for i,chunk in enumerate(pd.read_csv(data/f"{split}.csv.gz",usecols=KEY+TEXT+["day"],
                    dtype=dict.fromkeys(KEY+TEXT,"string"), chunksize=70000)):
            for d,df in chunk.groupby("day",sort=False):
                path = parts/f"{d}-{i}.pkl"
                df.drop(columns="day").to_pickle(path)
                files[d].append(path)
        for d in days:
            raw = pd.concat([pd.read_pickle(p) for p in files[d]],ignore_index=True)
            raw = raw.sort_values(KEY,ignore_index=True)
            full = pd.read_pickle(CACHE/f"{split}-{d}.pkl")
            if not all(np.array_equal(raw[k].to_numpy(), full[k].to_numpy()) for k in KEY):
                raise ValueError("Ключи не совпали")
            # Столбцы для E8 берём по всем показам, в том числе неактивным.
            short = full[["query_key","category","location_id"]+VALUES].copy()
            del full
            raw["norm"] = raw.title.fillna("").map(lambda s:" ".join(tokenize(s)[0]))
            short["title_key"] = key_hash(raw.norm)
            short.to_pickle(WORK/f"stats-{d}.pkl")
            raw.to_pickle(WORK/f"raw-{d}.tmp")
            (WORK/f"raw-{d}.tmp").replace(WORK/f"raw-{d}.pkl")
            print("Тексты",d,len(raw),flush=True)
            for p in files[d]:
                p.unlink()
            del raw, short
            tokenize.cache_clear()

def make_test():
    for d in TEST:
        f = pd.read_pickle(CACHE/f"test-{d}.pkl")
        raw = pd.read_pickle(WORK/f"raw-{d}.pkl")
        lexical_features(f,raw[KEY+TEXT])
        f.to_pickle(WORK/f"test-{d}.pkl")
        del raw,f

def positions(d):
    if d in TEST:
        return slice(None)
    full = pd.read_pickle(CACHE/f"train-{d}.pkl")
    idx = full.search_id.isin(full.loc[full.target.gt(0),"search_id"]).to_numpy()
    if not full.loc[idx,KEY].reset_index(drop=True).equals(read(d)[KEY]):
        raise ValueError("Порядок активных выдач")
    return idx

def block_write(name,d,x):
    keys = read(d)[KEY]
    if len(keys)!=len(x):
        raise ValueError("Неверная длина признаков")
    out = pd.concat([keys,x.reset_index(drop=True).astype("float32")],axis=1)
    out.to_pickle(WORK/f"{name}-{d}.tmp")
    (WORK/f"{name}-{d}.tmp").replace(WORK/f"{name}-{d}.pkl")

def stats(paths):
    if not paths:
        return None
    source = pd.concat([pd.read_pickle(WORK/f"stats-{d}.pkl") for d in paths],ignore_index=True)
    g = source.groupby("query_key",sort=False)
    table = g[VALUES].agg(["mean","median"])
    freq = {"query_key":g.size(),"title_key":source.title_key.value_counts(sort=False)}
    local = {}
    for col in ("query_key","category"):
        k = source.groupby([col,"location_id"],sort=False,dropna=False).size()
        local[col] = k / source.groupby(col,sort=False).size().reindex(k.index.get_level_values(0)).to_numpy()
    return table,freq,local

def transform(x,s):
    out = {}
    for col in VALUES:
        for method in ("mean","median"):
            out[f"q_{col}_{method}"] = x[col]-x.query_key.map(s[0][col,method]) if s else np.nan
    for col in ("query_key","title_key"):
        out[col+"_freq"] = np.log1p(x[col].map(s[1][col]).fillna(0)) if s else 0.
    for col in ("query_key","category"):
        keys = pd.MultiIndex.from_frame(x[[col,"location_id"]])
        out[col+"_location_share"] = s[2][col].reindex(keys,fill_value=0.).to_numpy() if s else 0.
    return pd.DataFrame(out,index=x.index)

def e8(name,days):
    shared = stats(ALL) if name=="E8_all" else None
    for d in days:
        x = pd.read_pickle(WORK/f"stats-{d}.pkl").iloc[positions(d)].reset_index(drop=True)
        scope = shared if shared is not None else stats([t for t in ALL if t<d])
        block_write(name,d,transform(x,scope))
        print(name,d,len(x),flush=True)
        del scope,x

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    args=ap.parse_args()
    raw_days(args.data)
    for name in ("E8_all","E8_past"):
        e8(name,DAYS)
