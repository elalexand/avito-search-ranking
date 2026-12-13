"""Временная проверка двух ансамблей и выбор весов на днях 2 и 3."""
import argparse
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train_ranker import prepare_inputs
from ranking.base import CV, DAYS, KEY, fit, read, score, training
from ranking.blend import group_info, mix, normalize
from ranking.metrics import QueryMetric


def train_days(day):
    return [d for d in DAYS if d <= day - 2]


def paired_interval(parts):
    """Парный бутстреп по выдачам с сохранением размера каждого дня."""
    rng = np.random.default_rng(42)
    sums = np.zeros(1500)
    for values in parts:
        for start in range(0, len(sums), 30):
            sums[start:start + 30] += rng.choice(values, (30, len(values))).sum(axis=1)
    return np.quantile(sums / sum(map(len, parts)), [.025, .975])


def choose(deltas):
    """Ключ i задаёт вес первого ансамбля i/10."""
    if set(deltas) != set(CV):
        raise ValueError("Для выбора нужны только дни 2 и 3")
    eligible = {}
    for i in deltas[2]:
        samples = [deltas[d][i] for d in CV]
        pooled = np.concatenate(samples).mean()
        if pooled >= .001 and all(np.mean(x) > 0 for x in samples):
            eligible[i] = pooled
    return max(eligible, key=eligible.get, default=None)


def evaluate(frame, base, extra, grid):
    for pred in (base, extra):
        if not pred[KEY].equals(frame[KEY]):
            raise ValueError("Порядок кандидатов не совпадает")
    metric = QueryMetric(frame)
    raw = metric.per_search(base.score).to_numpy()
    groups, _ = group_info(frame)
    parts = [normalize(pred.score, groups) for pred in (base, extra)]
    print(f"Базовый ансамбль {raw.mean():.8f}, расширенный {metric.mean(extra.score):.8f}")
    return {i: metric.per_search(mix(parts, (i / 10, (10 - i) / 10))).to_numpy() - raw
            for i in grid}


def fold(day, grid):
    print(f"День {day}, обучение на {train_days(day)}", flush=True)
    frame = read(day)
    base = score(fit(training(train_days(day))), frame)
    blocks = ["query_stats"]
    extra = score(fit(training(train_days(day), blocks)), read(day, blocks))
    return evaluate(frame, base, extra, grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data.resolve()
    with TemporaryDirectory() as tmp, chdir(tmp):
        prepare_inputs(data)
        deltas = {day: fold(day, range(1, 10)) for day in CV}
        i = choose(deltas)
        if i is None:
            print("Ни одна пара весов не прошла порог")
            return
        samples = [deltas[d][i] for d in CV]
        print("Веса", i / 10, (10 - i) / 10)
        print("Δ по дням", [float(x.mean()) for x in samples])
        print("Δ CV", np.concatenate(samples).mean(), "95% ДИ", paired_interval(samples))
        print("Δ на контроле", fold(4, [i])[i].mean())


if __name__ == "__main__":
    main()
