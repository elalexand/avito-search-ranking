"""Проверка содержимого .txt независимым декодированием всех позиций."""
import argparse
import base64
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from ranking.features import KEY


def verify(data, submission, packed):
    frame = pd.read_csv(submission, dtype={c: "string" for c in KEY},
                        float_precision="round_trip")
    template = pd.read_csv(data / "sample_submission.csv", usecols=KEY,
                           dtype={c: "string" for c in KEY})
    assert list(frame) == KEY + ["score"]
    assert frame[KEY].equals(template)
    assert not frame.duplicated(KEY).any() and np.isfinite(frame.score).all()
    header, fingerprint, encoded = packed.read_text(encoding="ascii").splitlines()
    reference = (data / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    assert header == reference[0] == "BOOTCAMP-TOP10-1"
    assert fingerprint == reference[1], "Другой набор кандидатов"
    frame = frame.sort_values(KEY)
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    dtype = "u1" if sizes.max() <= 256 else ("<u2" if sizes.max() <= 65536 else "<u4")
    positions = np.frombuffer(zlib.decompress(base64.b64decode(encoded, validate=True)),
                              dtype=dtype)
    starts = np.cumsum(sizes) - sizes
    scores = frame.score.to_numpy()
    expected = np.concatenate([np.argsort(-scores[start:start + size], kind="stable")[:10]
                               for start, size in zip(starts, sizes)])
    np.testing.assert_array_equal(positions, expected)
    print(f"Проверены {len(frame):,} пар, {len(sizes):,} выдач и {len(expected):,} позиций.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--submission", type=Path, default=Path("submission.csv"))
    parser.add_argument("--packed", type=Path, default=Path("submission-top10.txt"))
    args = parser.parse_args()
    verify(args.data, args.submission, args.packed)
