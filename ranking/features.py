"""Признаки показа. При расчёте относительных величин нужна полная выдача."""
from functools import lru_cache
import re

import numpy as np
import pandas as pd

KEY = ["search_id", "item_id"]
TEXT = ["query", "title"]
HISTORY_KEYS = ["item_key", "query_item_key", "location_id", "cat_location"]
TOKEN_RE = re.compile(r"[a-zа-яё]+|\d+", flags=re.I)
TEXT_FEATURES = [
    "query_tokens", "title_tokens", "token_coverage", "token_precision",
    "prefix_coverage", "prefix_jaccard", "number_coverage", "query_in_title",
    "first_word_match", "masked_title",
]


@lru_cache(maxsize=65_536)
def tokenize(value):
    tokens = tuple(TOKEN_RE.findall(value.casefold().replace("ё", "е")))
    unique = frozenset(tokens)
    return (tokens, unique, frozenset(t[:4] for t in unique),
            frozenset(t for t in unique if t.isdigit()))


def match_text(query, title):
    q, qw, qp, qd = tokenize(query)
    t, tw, tp, td = tokenize(title)
    shared = len(qw & tw)
    prefixes = len(qp & tp)
    return (len(q), len(t), shared / max(1, len(qw)), shared / max(1, len(tw)),
            prefixes / max(1, len(qp)), prefixes / max(1, len(qp | tp)),
            len(qd & td) / len(qd) if qd else np.nan,
            int(bool(q) and (' ' + ' '.join(q) + ' ') in (' ' + ' '.join(t) + ' ')),
            int(bool(q and t) and q[0][:4] == t[0][:4]),
            int("[скрыто]" in title.casefold()))


def key_hash(series):
    return pd.util.hash_pandas_object(series, index=False).to_numpy(np.uint64)


def row_features(frame):
    strings = frame[TEXT].fillna("")
    pairs = zip(strings["query"], strings["title"])
    values = np.array([match_text(q, t) for q, t in pairs], dtype=np.float32)
    out = frame.drop(columns=TEXT).copy()
    out[TEXT_FEATURES] = values
    out["query_key"] = key_hash(strings["query"])
    out["item_key"] = key_hash(frame["item_id"])
    out["query_item_key"] = key_hash(pd.DataFrame({
        "query": out["query_key"], "item": out["item_key"],
    }))
    out["cat_location"] = key_hash(frame[["category", "location_id"]])
    for col in ["price", "item_age_days", "user_views_7d", "user_item_views_7d",
                "user_logcat_views_7d", "user_item_hours_since_view",
                "user_logcat_hours_since_view", "user_logcat_median_view_price_7d"]:
        out["log_" + col] = np.log1p(out[col].clip(lower=0))
    out["user_price_distance"] = out["price_vs_user_logcat_median_7d"].abs()
    out["seen_item"] = (out["user_item_views_7d"] > 0).astype("int8")
    return out


def group_features(frame):
    frame = frame.sort_values(KEY, ignore_index=True)
    groups = frame.groupby("search_id", sort=False)
    size = groups["item_id"].transform("size")
    frame["group_size"] = size
    for col in ["pctr", "log_price", "log_item_age_days", "prefix_coverage",
                "token_coverage", "user_price_distance", "user_item_views_7d"]:
        group = groups[col]
        frame[col + "_pct"] = group.rank(pct=True)
        frame[col + "_vs_mean"] = frame[col] - group.transform("mean")
    frame["pctr_gap_to_best"] = groups["pctr"].transform("max") - frame["pctr"]
    frame["pctr_spread"] = groups["pctr"].transform("std")
    frame["local_share"] = (frame.groupby(["search_id", "location_id"],
                                          sort=False)["item_id"].transform("size") / size)
    exclude = set(KEY + HISTORY_KEYS + ["query_key", "target", "day"])
    for col in frame.columns.difference(list(exclude)):
        frame[col] = frame[col].astype("float32")
    return frame


def past_features(frame, tables):
    """Сглаженные оценки по показам, завершившим окно в 24 часа."""
    for key, table in tables.items():
        n = frame[key].map(table["n"]).fillna(0).to_numpy(dtype=np.float32)
        gain = frame[key].map(table["gain"]).fillna(0).to_numpy(dtype=np.float32)
        # Один и тот же фиксированный prior доступен и на первом дне.
        frame[key + "_past_n"] = np.log1p(n)
        frame[key + "_past_gain"] = (gain + 30 * 0.02) / (n + 30)
    return frame


def predictors(frame):
    excluded = set(KEY + ["day", "target", "item_key", "query_key",
                          "query_item_key", "cat_location"])
    return [c for c in frame if c not in excluded]
