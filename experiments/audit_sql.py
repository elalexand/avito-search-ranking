"""Проверка истории item_id по исходным CSV через SQLite."""
import argparse
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd


def audit(data):
    samples = []
    for path in sorted(Path(".cache").glob("*-*.pkl")):
        frame = pd.read_pickle(path).sample(n=1000, random_state=42)
        samples.append(frame.assign(split=path.stem.split("-")[0])[
            ["split", "day", "item_id", "item_key_past_n", "item_key_past_gain"]])
    probes = pd.concat(samples, ignore_index=True)
    ids = set(probes.item_id)
    with sqlite3.connect(":memory:") as conn:
        probes[["split", "day", "item_id"]].drop_duplicates().to_sql("probes", conn, index=False)
        conn.execute("CREATE TABLE history(day INTEGER, item_id TEXT, target INTEGER)")
        for chunk in pd.read_csv(data / "train.csv.gz", usecols=["day", "item_id", "target"],
                                 dtype={"item_id":"string"}, chunksize=100000):
            chunk[chunk.item_id.isin(ids)].to_sql("history", conn, index=False, if_exists="append")
        conn.execute("CREATE INDEX item_day ON history(item_id,day)")
        out = pd.read_sql_query(Path(__file__).with_name("audit_item.sql").read_text(), conn, params={
            "test_start": int(probes.loc[probes.split.eq("test"), "day"].min())})
    joined = probes.merge(out, on=["split", "day", "item_id"], how="left", validate="many_to_one")
    np.testing.assert_allclose(joined.item_key_past_n, np.log1p(joined.n), rtol=1e-6)
    np.testing.assert_allclose(joined.item_key_past_gain, joined.past_gain, rtol=1e-6)
    print(f"SQLite: подтверждено {2*len(joined)} значений на {len(joined)} показах.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    audit(p.parse_args().data)
