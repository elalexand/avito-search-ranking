"""Базовые прогнозы на временных фолдах."""
import gc
import numpy as np
from ranking.base import (
    CACHE, BASE, WORK, REPORT, TEST, CV, DAYS, KEY, QueryMetric,
    read, training, cols, fit, score, sanity_check,
)

WORK.mkdir(exist_ok=True, parents=True)
REPORT.mkdir(exist_ok=True)

def baseline():
    sanity_check()
    reference = {2:0.3087397019032968,3:0.29375494622082826,4:0.30055673578073183}
    for d in (2,3,4):
        path = WORK / f"E5-{d}.pkl"
        if not path.exists():
            m = fit(training(range(d-1)))
            f = read(d)
            p = score(m,f)
            del m
            np.testing.assert_allclose(QueryMetric(f).mean(p.score),reference[d],atol=1e-12,rtol=0)
            p.to_pickle(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            del f,p
            gc.collect()
        print("E5",d,path,flush=True)

if __name__=="__main__":
    baseline()
