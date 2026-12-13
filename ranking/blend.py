"""Стандартизация внутри выдачи и взвешенная сумма прогнозов."""
import numpy as np
import pandas as pd


def group_info(frame):
    groups, _ = pd.factorize(frame.search_id, sort=False)
    sizes = np.bincount(groups)
    if not np.array_equal(groups, np.repeat(np.arange(len(sizes)), sizes)):
        raise ValueError("Строки выдачи должны идти подряд")
    return groups, sizes


def normalize(score, group):
    """Z-оценка с ddof=0. В выдачах без разброса возвращаем нули."""
    score = np.asarray(score, dtype=float)
    count = np.bincount(group)
    mean = np.bincount(group, weights=score) / count
    diff = score - mean[group]
    sd = np.sqrt(np.bincount(group, weights=diff**2) / count)[group]
    return np.divide(diff, sd, out=np.zeros_like(diff), where=sd > 1e-12)


def mix(x, weights):
    return sum(w * s for w, s in zip(weights, x, strict=True))
