"""Параметры и обучение LightGBM и CatBoost для ранжирования."""
from dataclasses import dataclass

import lightgbm as lgb
from catboost import CatBoostRegressor

from ranking.features import TEXT_FEATURES, predictors
from ranking.metrics import QueryMetric
from ranking.query_features import HISTORY, LEXICAL

SEED = 42
# Заранее зафиксированная сетка. Те же точки при наличии Optuna и без неё.
GRID = [
    ("lambda_small", "lambdarank", 15, 110, 130),
    ("lambda_medium", "lambdarank", 31, 140, 160),
    ("lambda_smooth", "lambdarank", 15, 210, 260),
    ("gain_l2", "regression", 31, 160, 180),
]
TEXT_PREFIXES = tuple(TEXT_FEATURES) + ("query_item_key_past",)


def fit_model(frame, config, use_text=True, use_pctr=True, *,
              learning_rate=0.055, seed=SEED):
    _, objective, leaves, trees, min_rows = config
    columns = [c for c in predictors(frame) if c != "location_id"]
    if not use_text:
        columns = [c for c in columns if not c.startswith(TEXT_PREFIXES)]
    if not use_pctr:
        columns = [c for c in columns if not c.startswith("pctr")]
    params = dict(objective=objective, n_estimators=trees, learning_rate=learning_rate,
                  num_leaves=leaves, min_child_samples=min_rows, reg_lambda=4,
                  max_bin=127, n_jobs=4, verbosity=-1, random_state=seed,
                  deterministic=True, force_col_wise=True, importance_type="gain")
    x = frame[columns]
    if objective == "lambdarank":
        model = lgb.LGBMRanker(**params, label_gain=[0, 1, 2, 3],
                               lambdarank_truncation_level=13)
        group = frame.groupby("search_id", sort=False).size().to_numpy()
        model.fit(x, frame.target, group=group, categorical_feature=["category"])
    else:
        # Ожидаемый вклад в нормализованную DCG внутри активной выдачи.
        metric = QueryMetric(frame)
        gain = metric.y / metric.ideal[metric.group]
        model = lgb.LGBMRegressor(**params)
        model.fit(x, gain, categorical_feature=["category"])
    return model.booster_


def predict(model, frame):
    return model.predict(frame[model.feature_name()], num_threads=4)


def cat_model():
    return CatBoostRegressor(
        iterations=350, depth=7, learning_rate=.055, l2_leaf_reg=4,
        thread_count=4, random_seed=42, loss_function="RMSE",
        one_hot_max_size=255, verbose=False, allow_writing_files=False)


@dataclass(frozen=True)
class Variant:
    history: bool = False
    bm25: bool = False
    trees: int = 160
    seeds: tuple = (SEED,)

    def select(self, frame):
        drop = []
        if not self.history:
            drop.extend(HISTORY)
        if not self.bm25:
            drop.extend(LEXICAL)
        return frame.drop(columns=drop)


def train_lgb(frame, variant, seed):
    name, objective, leaves, _, min_rows = GRID[-1]
    config = (name, objective, leaves, variant.trees, min_rows)
    return fit_model(variant.select(frame), config, seed=seed,
                     learning_rate=0.055 * 160 / variant.trees)


LGB_CONFIG = Variant(bm25=True, trees=160, seeds=(42, 2024, 7))
DAYS = range(5)
