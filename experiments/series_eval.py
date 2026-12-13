"""Раздельный запуск CV и контроля. Решения принимаются только из прогнозов CV."""
import argparse
import gc
import json
import numpy as np
import pandas as pd
from experiments.series_base import read, fit, training, score, cols, WORK, REPORT, CV, QueryMetric, KEY

BLOCKS = ("E8_all","E8_past","E9","E10")
RANKS = ("E11_yeti","E11_lambda")
NAMES = ("E5",)+BLOCKS+RANKS
LIMIT = .001
REPEATS = 1500

def path(name,d):
    return WORK/f"{name}-{d}.pkl" if name=="E5" else WORK/f"pred-{name}-{d}.pkl"

def predictions(name,d):
    f=pd.read_pickle(path(name,d))
    if not f[KEY].equals(read(d)[KEY]):
        raise ValueError(f"Неверный порядок строк {name} {d}")
    return f

def run_block(name,d,blocks):
    if path(name,d).exists():
        return
    train = training(range(d-1),blocks)
    base_columns = set(read(0).columns)
    extra = [c for c in train if c not in base_columns]
    # Признак, постоянный на всём обучении, не может образовать разбиение.
    # Удаляем такие признаки до обучения, исключая побочный эффект смены seed/индексов.
    constant = [c for c in extra if train[c].nunique(dropna=False)<=1]
    train = train.drop(columns=constant)
    print(name,d,"доступно",len(extra)-len(constant),"из",len(extra),flush=True)
    if len(extra)==len(constant):
        p = predictions("E5",d)
    else:
        models = fit(train)
        del train
        p = score(models,read(d,blocks))
    p.to_pickle(path(name,d))
    gc.collect()

def boot(parts):
    rng=np.random.default_rng(42)
    res=np.zeros(REPEATS)
    for x in parts:
        for start in range(0,REPEATS,30):
            res[start:start+30]+=rng.choice(x,(30,len(x)),replace=True).sum(axis=1)
    return np.quantile(res/sum(map(len,parts)),[.025,.975])

def passes(delta2,delta3,pooled):
    return bool(delta2>0 and delta3>0 and pooled>=LIMIT)

def evaluate(name,days):
    result={}
    diffs=[]
    for d in days:
        metric=QueryMetric(read(d))
        base=metric.per_search(predictions("E5",d).score).to_numpy()
        cur=metric.per_search(predictions(name,d).score).to_numpy()
        diff=cur-base
        diffs.append(diff)
        low,high=boot([diff])
        result.update({f"day{d}":cur.mean(),f"delta{d}":diff.mean(),
                       f"low{d}":low,f"high{d}":high,f"n{d}":len(cur)})
    if tuple(days)==CV:
        low,high=boot(diffs)
        pooled=np.concatenate(diffs).mean()
        result.update(cv=np.average([result["day2"],result["day3"]],weights=list(map(len,diffs))),
                      delta_cv=pooled,low_cv=low,high_cv=high,
                      macro_delta=(result["delta2"]+result["delta3"])/2)
        result["decision"]="baseline" if name=="E5" else ("accepted" if passes(
            result["delta2"],result["delta3"],pooled) else "rejected")
    return result

def report(rows):
    pd.DataFrame(rows).to_csv(REPORT/"experiments.csv",index=False)

def process_block(name,days):
    for d in days:
        run_block(name,d,[name])
    if tuple(days)==CV:
        print(name,evaluate(name,CV),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=BLOCKS)
    args=p.parse_args()
    for name in args.names:
        process_block(name,CV)
