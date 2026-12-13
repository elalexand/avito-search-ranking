"""Сверка итоговых скоров и метрик через независимую сортировку pandas."""
import json
import numpy as np
import pandas as pd
from .round_fit import ROOT, KEY, WORK, read
from .make_e13_e14 import RESULTS, LOCK, REPORT, EXPECTED, winner

def z(s, groups):
    g=s.groupby(groups,sort=False)
    sd=g.transform("std",ddof=0)
    return ((s-g.transform("mean"))/sd).where(sd>1e-12,0.)

def dcg(f,values):
    t=f.assign(value=values).sort_values(["search_id","value","item_id"],ascending=[True,False,True])
    rank=t.groupby("search_id",sort=False).cumcount()
    return (t.target/np.log2(rank+2)).where(rank<10,0.).groupby(t.search_id).sum()

def run():
    plan=json.loads(LOCK.read_text())
    assert plan["days"]==[2,3] and plan["selected"]==winner(plan["rows"])
    results=pd.read_csv(RESULTS,float_precision="round_trip").set_index("experiment")
    for row in plan["rows"]:
        name=row["experiment"]
        assert results.loc[name,"decision"]==row["decision"]
        for k in ["day2","day3","cv","delta_cv"]:
            assert row[k]==results.loc[name,k]
    diagnostic=[]
    samples={name:[] for name in results.index}
    for d in range(5):
        features=pd.read_pickle(ROOT/f"E13-{d}.pkl")
        factors=features.filter(regex="^k_")
        corrected=features.filter(regex="^adjusted_")
        assert len(factors.columns)==len(corrected.columns)==4
        expected=read(d)
        assert features[KEY].equals(expected[KEY])
        np.testing.assert_allclose(corrected.to_numpy(),
                factors.to_numpy()*expected.pctr.to_numpy()[:,None],rtol=2e-7)
        if d<2:
            assert factors.eq(1.).all().all()
        diagnostic.append(dict(day=d,rows=len(features),**factors.median().to_dict(),
                               any_adjusted_gt_1=corrected.gt(1).any(axis=1).mean()))
        if d<2:
            continue
        f=expected[KEY+["target"]]
        ideal=dcg(f,f.target)
        for name,row in results.iterrows():
            if name=="E12":
                predicted=pd.read_pickle(WORK/f"pred-E12-{d}.pkl")
            else:
                predicted=pd.read_pickle(ROOT/f"pred-{name}-{d}.pkl")
                check=np.zeros(len(f))
                for arm,w in [("E5",.1),("E8_all",.9)]:
                    a=pd.read_pickle(ROOT/f"{name}-{arm}-{d}.pkl")
                    assert a[KEY].equals(f[KEY])
                    check+=w*z(.5*(a.lgb+a.cat),a.search_id).to_numpy()
                np.testing.assert_allclose(predicted.score,check,atol=1e-8,rtol=1e-8)
            assert predicted[KEY].equals(f[KEY])
            scores=dcg(f,predicted.score)/ideal
            assert scores.notna().all() and len(scores)==row[f"n{d}"]
            np.testing.assert_allclose(scores.mean(),row[f"day{d}"],rtol=0,atol=1.e-12)
            if d<4:
                samples[name].append(scores)
    for name,parts in samples.items():
        np.testing.assert_allclose(pd.concat(parts).mean(),results.loc[name,"cv"],atol=1.e-12,rtol=0)
    pd.DataFrame(diagnostic).to_csv(REPORT/"e13_diagnostics.csv",index=False)
    print("Проверены все ключи, веса и NDCG для E12–E14, выбор на CV и признаки E13.")

if __name__=="__main__":
    run()
