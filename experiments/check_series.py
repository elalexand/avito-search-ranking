"""Проверка результатов другим расчётом NDCG через сортировку таблицы."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.series_base import read, WORK, REPORT, KEY
from experiments.series_eval import path, passes
from experiments.series_selection import LOCK
from experiments.series_submit import selected

def independent(frame,score):
    temp=frame[KEY+["target"]].assign(score=score)
    def dcg(col):
        ranked=temp.sort_values(["search_id",col,"item_id"],ascending=[True,False,True])
        pos=ranked.groupby("search_id",sort=False).cumcount()
        return (ranked.target/np.log2(pos+2)).where(pos<10,0).groupby(ranked.search_id).sum()
    return dcg("score")/dcg("target")

def audit_blend(plan,winner):
    """Независимая сверка весов E12, включая все строки генерации."""
    if winner!="E12":
        return 0
    from experiments.series_base import TEST
    from experiments.series_submit import part
    cfg=plan["config"]["E12"]
    file=Path("candidates/E12/submission.csv")
    test=pd.read_csv(file,dtype=dict.fromkeys(KEY,"string"),float_precision="round_trip").set_index(KEY)
    total=0
    for d in [2,3,4,*TEST]:
        def data(k):
            return pd.read_pickle(part(k,d) if d in TEST else path(k,d))
        def standardized(k):
            f=data(k)
            g=f.groupby("search_id",sort=False).score
            std=g.transform("std",ddof=0)
            return ((f.score-g.transform("mean"))/std).where(std>1.e-12,0.)
        manual=sum(w*standardized(k) for w,k in zip(cfg["weights"],cfg["members"]))
        if d in TEST:
            idx=pd.MultiIndex.from_frame(data(cfg["members"][0])[KEY])
            actual=test.score.reindex(idx)
            total+=len(actual)
        else:
            actual=data("E12").score
        np.testing.assert_allclose(actual,manual,atol=1e-8,rtol=1e-8)
    if total!=len(test):
        raise ValueError("Не все пары E12 проверены")
    return total

def main():
    plan=json.loads(LOCK.read_text())
    winner=selected(plan)
    data=pd.read_csv(REPORT/"experiments.csv",float_precision="round_trip").set_index("experiment")
    evidence={"winner":winner,"e5_hashes":{},"bootstrap":plan["bootstrap"]}
    assert plan["bootstrap"]==1500 and plan["threshold"]==.001
    for d in [2,3,4]:
        f=read(d)
        base=pd.read_pickle(path("E5",d))
        assert base[KEY].equals(f[KEY])
        np.testing.assert_array_equal(base.score,(base.cat+base.lgb)/2)
        evidence["e5_hashes"][d]=hashlib.sha256(path("E5",d).read_bytes()).hexdigest()
        for k,r in data.iterrows():
            if r.decision=="skipped":
                continue
            p=pd.read_pickle(path(k,d))
            assert p[KEY].equals(f[KEY]) and np.isfinite(p.score).all()
            if k in ("E5",winner):
                scores=independent(f,p.score)
                assert len(scores)==r[f"n{d}"] and scores.notna().all()
                np.testing.assert_allclose(scores.mean(),r[f"day{d}"],atol=1e-12,rtol=0)
            np.testing.assert_allclose(r[f"day{d}"]-data.loc["E5",f"day{d}"],
                                      r[f"delta{d}"],atol=1e-12,rtol=0)
    for k,r in data.iterrows():
        if r.decision=="skipped":
            continue
        cv=(r.day2*r.n2+r.day3*r.n3)/(r.n2+r.n3)
        np.testing.assert_allclose(cv,r.cv,atol=1e-12,rtol=0)
        if k!="E5":
            assert passes(r.delta2,r.delta3,r.delta_cv)==(r.decision=="accepted")
        assert r.decision==next(t["decision"] for t in plan["rows"] if t["experiment"]==k)
    evidence["test_blend_checked"]=audit_blend(plan,winner)
    if winner:
        file=Path("candidates")/winner/("ensemble-"+winner.lower().replace("_","-")+"-top10.txt")
        payload=file.read_bytes()
        assert len(payload.splitlines())==3 and payload.startswith(b"BOOTCAMP-TOP10-1\n")
        evidence.update(file=str(file),sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload))
    (REPORT/"series_audit.json").write_text(json.dumps(evidence,indent=2))
    print("Проверены CV, итоговый выбор, ключи, NDCG@10 E5 и лучшей модели",winner)

if __name__=="__main__":
    main()
