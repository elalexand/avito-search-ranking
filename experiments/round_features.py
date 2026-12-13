"""Новые признаки для отдельных экспериментов E13 и E14."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.series_base import WORK, CACHE, DAYS, TEST, KEY, read
from ranking.data import positions

ROOT = CACHE / "round13"
ROOT.mkdir(exist_ok=True,parents=True)
ALPHA = 5.
AGE_CUTS = [1, 3, 7, 14, 30, 60, 90, 180, 365, 730]
NAMES = ("cat_age", "cat_price", "place", "word")

def inputs(d, history=False):
    if history and d not in DAYS:
        raise ValueError("Исторические метки разрешены только из train")
    if history:
        f = pd.read_pickle(CACHE / f"train-{d}.pkl")
        idx = f.target.gt(0).to_numpy()
        f = f.loc[idx].reset_index(drop=True)
    else:
        idx = positions(d)
        f = read(d).drop(columns="target", errors="ignore")
    raw = pd.read_pickle(WORK / f"raw-{d}.pkl").iloc[idx]
    if not f.day.eq(d).all() or not all(np.array_equal(f[k].to_numpy(),raw[k].to_numpy()) for k in KEY):
        raise ValueError(f"Не совпадают ключи дня {d}")
    f["norm"] = raw.norm.to_numpy()
    return f

def segments(f):
    age = np.searchsorted(AGE_CUTS, f.item_age_days.to_numpy(), side="right")
    # log1p сохраняет порядок неотрицательных цен. Для совпадений используется средний ранг.
    decile = np.clip(np.ceil(f.log_price_pct.to_numpy(dtype=float)*10-1.e-6).astype(int)-1,0,9)
    cat = f.category.to_numpy(dtype=np.int64)
    return (cat*100 + age, cat*100 + decile, f.location_id.fillna(-1).to_numpy())

class Residual:
    def __init__(self, alpha=ALPHA):
        if alpha <= 0:
            raise ValueError("Нужно положительное сглаживание")
        self.alpha=alpha
        self.tables=[defaultdict(lambda: [0,0.]) for _ in NAMES]

    def update(self, f):
        # По условию и число, и сумма pctr относятся к положительным показам.
        pos=f.loc[f.target.gt(0)]
        for keys,table in zip(segments(pos), self.tables[:3]):
            grouped=pd.Series(pos.pctr.to_numpy(dtype=float)).groupby(keys, sort=False).agg(["size","sum"])
            for key,n,total in grouped.itertuples():
                entry=table[key]
                entry[0]+=n
                entry[1]+=total
        for title,pctr in zip(pos.norm,pos.pctr):
            for token in dict.fromkeys(title.split()):
                entry=self.tables[3][token]
                entry[0]+=1
                entry[1]+=float(pctr)

    def transform(self,f):
        p=f.pctr.to_numpy(dtype=float)
        maps=[{k:(n+self.alpha)/(s+self.alpha) for k,(n,s) in table.items()} for table in self.tables]
        ks=[pd.Series(key).map(table).fillna(1.).to_numpy() if table else np.ones(len(f))
            for key,table in zip(segments(f),maps[:3])]
        def title_ratio(title):
            words=dict.fromkeys(title.split())
            return sum(maps[3].get(w,1.) for w in words)/len(words) if words else 1.
        ks.append(np.fromiter((title_ratio(t) for t in f.norm),float,count=len(f)) if maps[3] else np.ones(len(f)))
        out={}
        for name,k in zip(NAMES,ks):
            out["k_"+name]=k
            out["adjusted_"+name]=k*p
        return pd.DataFrame(out,dtype="float32")

def history_days(d):
    return tuple(t for t in DAYS if t<=d-2)

def save_block(name,d,f,x):
    if len(f)!=len(x) or np.isinf(x.to_numpy()).any():
        raise ValueError("Ошибка в признаках")
    path=ROOT/f"{name}-{d}.pkl"
    pd.concat([f[KEY].reset_index(drop=True),x.reset_index(drop=True)],axis=1).to_pickle(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)

def build_e13(days):
    state=Residual()
    used=set()
    for d in sorted(days):
        for t in history_days(d):
            if t not in used:
                state.update(inputs(t,history=True))
                used.add(t)
        f=inputs(d)
        x=state.transform(f)
        save_block("E13",d,f,x)
        print("E13",d,"метки",sorted(used),"строк",len(x),"уникальных k",x.iloc[:,::2].nunique().tolist(),flush=True)
        del f,x
