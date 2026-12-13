"""Работа с полными выдачами и обучение базовых ансамблей."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.models import DAYS, LGB_CONFIG, cat_model, predict, train_lgb
from ranking.features import KEY, predictors
from ranking.query_features import HISTORY, LEXICAL
from ranking.metrics import QueryMetric, sanity_check

if np.__version__.startswith("1."):
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

CACHE = Path(".cache")
BASE = CACHE / "improve"
WORK = CACHE / "series"
REPORT = Path("reports")
TEST = (8, 9, 10, 11, 12)
CV = (2, 3)


def read(day, blocks=()):
    source = BASE if day in DAYS else WORK
    split = "train" if day in DAYS else "test"
    f = pd.read_pickle(source / f"{split}-{day}.pkl")
    if not f.day.eq(day).all() or (day in DAYS) != ('target' in f):
        raise ValueError("Неверный день")
    for block in blocks:
        x = pd.read_pickle(WORK / f"{block}-{day}.pkl")
        if not x[KEY].equals(f[KEY]):
            raise ValueError(f"Порядок строк {block} отличается")
        cols = x.columns.drop(KEY)
        f[cols] = x[cols]
    return f


def training(days, blocks=()):
    return pd.concat([read(d, blocks) for d in days], ignore_index=True)


def cols(frame, bm25):
    drop = set(HISTORY + ["location_id"] + ([] if bm25 else LEXICAL))
    return [c for c in predictors(frame) if c not in drop]


def fit(train):
    names = cols(train, False)
    metric = QueryMetric(train)
    if not metric.active.all():
        raise ValueError("Нужны целые активные выдачи")
    y = metric.y / metric.ideal[metric.group]
    del metric
    cat = cat_model()
    cat.fit(train[names].astype({"category": "int32"}), y, cat_features=["category"])
    del y
    models = [train_lgb(train, LGB_CONFIG, seed) for seed in LGB_CONFIG.seeds]
    if any(m.feature_name() != cols(train, True) for m in models):
        raise ValueError("Неверные признаки")
    return cat, models


def score(models, frame):
    cat, lgb = models
    x = frame[cat.feature_names_].astype({"category": "int32"})
    c = cat.predict(x, thread_count=4)
    mean_lgb = np.mean([predict(m, frame) for m in lgb], axis=0)
    return frame[KEY].assign(lgb=mean_lgb, cat=c, score=(mean_lgb + c) / 2)
