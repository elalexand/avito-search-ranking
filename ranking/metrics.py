"""Оценка с линейным gain, точным разрешением ничьих и весом 1 на выдачу."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


class QueryMetric:
    def __init__(self, frame):
        self.group, self.names = pd.factorize(frame.search_id, sort=True)
        self.tie, _ = pd.factorize(frame.item_id, sort=True)
        self.y = frame.target.to_numpy(dtype=float)
        self.count = np.bincount(self.group)
        self.position = np.arange(len(frame)) - np.repeat(
            np.cumsum(self.count) - self.count, self.count)
        self.top = self.position < 10
        self.discount = 1 / np.log2(self.position[self.top] + 2)
        self.ideal = self.dcg(self.order(self.y))
        self.active = self.ideal > 0

    def order(self, score):
        score = np.asarray(score, dtype=float)
        if score.shape != self.y.shape or not np.isfinite(score).all():
            raise ValueError("Некорректный скор")
        return np.lexsort((self.tie, -score, self.group))

    def dcg(self, order):
        top = order[self.top]
        return np.bincount(self.group[top], weights=self.y[top] * self.discount,
                           minlength=len(self.count))

    def per_search(self, score):
        dcg = self.dcg(self.order(score))
        result = np.full_like(dcg, np.nan)
        np.divide(dcg, self.ideal, out=result, where=self.active)
        return pd.Series(result, index=self.names, name="ndcg")

    def mean(self, score):
        return float(self.per_search(score).mean())

    def diagnostics(self, score):
        top = np.zeros(len(score), dtype=bool)
        top[self.order(score)[self.top]] = True
        event = self.y > 0
        contact = self.y == 3
        tn, fp, fn, tp = confusion_matrix(event, top, labels=[False, True]).ravel()
        return {"ndcg10": self.mean(score), "ap_action": average_precision_score(event, score),
                "ap_contact": average_precision_score(contact, score),
                "auc_action": roc_auc_score(event, score),
                "recall_contact_top10": top[contact].mean(),
                "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def sanity_check():
    # Лексикографически "10" идёт раньше "2". Пустая выдача не входит в среднее.
    group = pd.DataFrame({"search_id": ["b", "a", "a"], "item_id": ["z", "2", "10"],
                          "target": [0, 3, 1]})
    metric = QueryMetric(group)
    discount = 1 / np.log2(3)
    assert np.isclose(metric.mean([0, 0, 0]), (1 + 3 * discount) / (3 + discount))
    assert metric.mean([0, 1, 0]) == 1.0
    many = pd.DataFrame({"search_id": "x", "item_id": [str(i) for i in range(11)],
                         "target": [0] * 10 + [3]})
    assert QueryMetric(many).mean(-np.arange(11)) == 0.0
