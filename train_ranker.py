"""Обучить ансамбль LightGBM и CatBoost и проверить топ-10 для Stepik."""
import argparse
import gc
import hashlib
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ranking.base import BASE, CACHE, DAYS, KEY, TEST, WORK, fit, read, score, training
from ranking.blend import group_info, mix, normalize
from ranking.data import build_query_stats, make_test, raw_days
from ranking.pack_submission import align_predictions, pack_submission
from ranking.prepare import prepare
from ranking.query_features import prepare_extras
from ranking.verify import verify

WEIGHTS = (0.1, 0.9)
FILES = ("train.csv.gz", "test.csv.gz", "sample_submission.csv", "packed_sample_submission.csv")


def prepare_inputs(data):
    """Изолированная подготовка без чтения кэшей других запусков."""
    WORK.mkdir(parents=True, exist_ok=True)
    prepare(data, CACHE, Path("reports"))
    prepare_extras(data, CACHE, BASE)
    raw_days(data)
    make_test()
    build_query_stats((*DAYS, *TEST))


def blend(baseline, extended):
    if not baseline[KEY].equals(extended[KEY]):
        raise ValueError("Порядок пар в двух прогнозах различается")
    groups, _ = group_info(baseline)
    values = [normalize(part.score, groups) for part in (baseline, extended)]
    return baseline[KEY].assign(score=mix(values, WEIGHTS))


def predict_parts(stage):
    """Держим в памяти одну группу моделей и одну порцию теста."""
    for name, blocks in (("baseline", ()), ("query_stats", ("query_stats",))):
        print(f"Обучение {name} на днях 0–4", flush=True)
        models = fit(training(DAYS, blocks))
        for day in TEST:
            frame = read(day, blocks)
            result = score(models, frame)[KEY + ["score"]]
            result.to_pickle(stage / f"{name}-{day}.pkl")
            del frame, result
        del models
        gc.collect()


def save_result(data, stage):
    parts = []
    for day in TEST:
        a = pd.read_pickle(stage / f"baseline-{day}.pkl")
        b = pd.read_pickle(stage / f"query_stats-{day}.pkl")
        parts.append(blend(a, b))
    types = dict.fromkeys(KEY, "string")
    template = pd.read_csv(data / "sample_submission.csv", usecols=KEY, dtype=types)
    scores = align_predictions(template, pd.concat(parts, ignore_index=True))
    csv, txt = stage / "submission.csv", stage / "submission.txt"
    scores.to_csv(csv, index=False)
    candidates = pd.read_csv(data / "test.csv.gz", usecols=KEY, dtype=types)
    txt.write_text(pack_submission(align_predictions(candidates, scores)), encoding="ascii")
    del parts, scores, template, candidates
    verify(data, csv, txt)
    return csv, txt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    reference = Path(__file__).resolve().with_name("submission.txt")
    if output == reference.parent or output == data:
        parser.error("Для результатов укажите отдельный каталог, например output/")
    missing = [f for f in FILES if not (data / f).is_file()]
    if missing:
        parser.error(f"В {data} отсутствуют " + ", ".join(missing))
    if not __debug__:
        parser.error("Запускайте без -O, чтобы включить все проверки")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        with chdir(stage):
            prepare_inputs(data)
            predict_parts(stage)
            csv, txt = save_result(data, stage)
        digest = hashlib.sha256(txt.read_bytes()).hexdigest()
        print("SHA-256", digest)
        if reference.exists():
            print("Совпадение с принятым ответом:", reference.read_bytes() == txt.read_bytes())
        for file in (csv, txt):
            print(file.replace(output / file.name))


if __name__ == "__main__":
    main()
