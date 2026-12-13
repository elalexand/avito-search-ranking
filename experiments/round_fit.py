"""Сохранение обоих компонентов и итоговых прогнозов без изменения E12."""
import gc
import numpy as np
import pandas as pd
from experiments.series_base import read, fit, score, WORK, KEY, DAYS, TEST, QueryMetric
from experiments.series_rank import normalize
from .round_features import ROOT

ARMS = ("E5","E8_all")
WEIGHTS = (0.1,0.9)

def data(d,arm,name):
    f=read(d,() if arm=="E5" else ("E8_all",))
    block=pd.read_pickle(ROOT/f"{name}-{d}.pkl")
    if not block[KEY].equals(f[KEY]):
        raise ValueError("Нарушен порядок строк")
    extra=list(block.columns.drop(KEY))
    f[extra]=block[extra]
    return f,extra

def blend(a,b):
    if not a[KEY].equals(b[KEY]):
        raise ValueError("Пары в компонентах отличаются")
    g=pd.factorize(a.search_id,sort=False)[0]
    return a[KEY].assign(score=WEIGHTS[0]*normalize(a.score,g)+WEIGHTS[1]*normalize(b.score,g))

def baseline(d):
    a=pd.read_pickle(WORK/f"E5-{d}.pkl")
    b=pd.read_pickle(WORK/f"pred-E8_all-{d}.pkl")
    frozen=pd.read_pickle(WORK/f"pred-E12-{d}.pkl")
    actual=blend(a,b)
    if not frozen[KEY].equals(actual[KEY]):
        raise ValueError("Неверные ключи базы")
    np.testing.assert_allclose(frozen.score,actual.score,atol=1e-12,rtol=0)
    return frozen

def fit_arm(name,arm,days,targets):
    if all((ROOT/f"{name}-{arm}-{d}.pkl").exists() for d in targets):
        return
    print(name,arm,"обучение",list(days),"проверка",list(targets),flush=True)
    parts=[]
    for day in days:
        frame,extra=data(day,arm,name)
        parts.append(frame)
    train=pd.concat(parts,ignore_index=True)
    del parts,frame
    if set(train.day.unique())!=set(days) or max(days)>min(targets)-2:
        raise ValueError("Нарушено временное разбиение")
    # Сохраняем все признаки, в том числе константы и копии pctr на первых фолдах.
    models=fit(train)
    del train
    cat,lgb=models
    if not set(extra).issubset(cat.feature_names_) or any(not set(extra).issubset(m.feature_name()) for m in lgb):
        raise ValueError("Пропущены новые признаки")
    print(name,arm,"CatBoost",len(cat.feature_names_),"LightGBM",len(lgb[0].feature_name()),flush=True)
    for d in targets:
        valid,_=data(d,arm,name)
        out=score(models,valid)
        path=ROOT/f"{name}-{arm}-{d}.pkl"
        out.to_pickle(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        del out,valid

def predict_round(name,targets):
    days=DAYS if tuple(targets)==TEST else range(targets[0]-1)
    for arm in ARMS:
        fit_arm(name,arm,days,targets)
        gc.collect()
    for d in targets:
        result=blend(*(pd.read_pickle(ROOT/f"{name}-{arm}-{d}.pkl") for arm in ARMS))
        result.to_pickle(ROOT/f"pred-{name}-{d}.pkl")
        if d in DAYS:
            f=read(d)
            if not result[KEY].equals(f[KEY]):
                raise ValueError("Ошибка ключей")
            m=QueryMetric(f)
            print(name,d,m.mean(result.score),"E12",m.mean(baseline(d).score),flush=True)
