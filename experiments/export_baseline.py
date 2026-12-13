"""Переносимая копия точных прогнозов E5 по каждой паре, без pickle."""
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    out=Path("reports/e5_predictions")
    out.mkdir(parents=True,exist_ok=True)
    for d in (2,3,4):
        f=pd.read_pickle(f".cache/series/E5-{d}.pkl")
        arrays={}
        for c in ("search_id","item_id"):
            arrays[c]=np.asarray(f[c].tolist(),dtype="S")
            assert np.array_equal(arrays[c].astype(str),f[c].to_numpy())
        for c in ("lgb","cat","score"):
            arrays[c]=f[c].to_numpy()
        path=out/f"day{d}.npz"
        np.savez_compressed(path,**arrays)
        with np.load(path,allow_pickle=False) as loaded:
            for c in f:
                np.testing.assert_array_equal(loaded[c],arrays[c])
        print(path,len(f))

if __name__=="__main__":
    main()
