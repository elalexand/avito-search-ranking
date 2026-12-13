"""E13 и E14 против неизменной E12. Никакой отправки на Stepik."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from experiments.series_base import CACHE, BASE, WORK, KEY, REPORT, DAYS, CV, TEST, QueryMetric, read
from ranking.data import raw_days, e8, make_test
from experiments.series_eval import boot
from .round_features import ROOT, build_e13
from .round_neighbors import build_e14
from .round_fit import predict_round, baseline, blend

EXPERIMENTS=("E13","E14")
FEATURES={"E13":build_e13, "E14":build_e14}
LOCK=REPORT/"e13_e14_selection.json"
RESULTS=REPORT/"e13_e14.csv"
EXPECTED={2:.3089108459367699,3:.295817000776033,4:.300583562233524}
THRESHOLD=.001

def ok(d2,d3,cv):
    return bool(np.isfinite([d2,d3,cv]).all() and d2>0 and d3>0 and cv>THRESHOLD)

def winner(rows):
    accepted=[r for r in rows if r["experiment"] in EXPERIMENTS
              and ok(r["delta2"],r["delta3"],r["delta_cv"])]
    return max(accepted,key=lambda row:row["cv"])["experiment"] if accepted else None

def prepare_clean(data):
    """Чистый запуск из архива, без перезаписи существующего кэша E12."""
    from ranking.prepare import prepare
    from ranking.query_features import prepare_extras
    from experiments.series_base import baseline as build_e5
    from experiments.series_eval import run_block
    if any(WORK.iterdir()) or any(BASE.glob("train-*.pkl")) or any(CACHE.glob("train-*.pkl")):
        raise FileExistsError("Используйте --prepare только в новой папке без старого кэша.")
    prepare(data,CACHE,REPORT/"prep")
    prepare_extras(data,CACHE,BASE)
    raw_days(data)
    e8("E8_all",DAYS)
    build_e5()
    for d in (2,3,4):
        run_block("E8_all",d,["E8_all"])
        p=blend(pd.read_pickle(WORK/f"E5-{d}.pkl"),pd.read_pickle(WORK/f"pred-E8_all-{d}.pkl"))
        p.to_pickle(WORK/f"pred-E12-{d}.pkl")

def features(name,days):
    missing=[d for d in days if not (ROOT/f"{name}-{d}.pkl").exists()]
    if missing:
        FEATURES[name](missing)

def evaluate(name,d):
    frame=read(d)
    metric=QueryMetric(frame)
    base=baseline(d)
    assert metric.active.all() and base[KEY].equals(frame[KEY])
    ref=metric.per_search(base.score).to_numpy()
    np.testing.assert_allclose(ref.mean(),EXPECTED[d],atol=1e-12,rtol=0)
    if name=="E12":
        return ref, np.zeros_like(ref)
    candidate=pd.read_pickle(ROOT/f"pred-{name}-{d}.pkl")
    if not candidate[KEY].equals(frame[KEY]):
        raise ValueError("Ошибка соответствия пар")
    cur=metric.per_search(candidate.score).to_numpy()
    return cur,cur-ref

def record(row,d,values,diff):
    low,high=boot([diff])
    row.update({f"day{d}":float(values.mean()),f"delta{d}":float(diff.mean()),
                f"low{d}":float(low),f"high{d}":float(high),f"n{d}":len(diff)})

def cv_row(name):
    row={"experiment":name,"extra_features":{"E12":0,"E13":8,"E14":4}[name]}
    scores,changes=[],[]
    for d in CV:
        cur,diff=evaluate(name,d)
        scores.append(cur)
        changes.append(diff)
        record(row,d,cur,diff)
    low,high=boot(changes)
    row.update(cv=float(np.concatenate(scores).mean()),delta_cv=float(np.concatenate(changes).mean()),
               low_cv=float(low),high_cv=float(high))
    row["decision"]="baseline" if name=="E12" else (
        "accepted" if ok(row["delta2"],row["delta3"],row["delta_cv"]) else "rejected")
    return row

def freeze():
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    rows=[cv_row("E12")]
    for name in EXPERIMENTS:
        features(name,range(4))
        for d in CV:
            if not (ROOT/f"pred-{name}-{d}.pkl").exists():
                predict_round(name,[d])
        rows.append(cv_row(name))
        pd.DataFrame(rows).to_csv(RESULTS,index=False)
    plan=dict(days=list(CV),threshold_strict=THRESHOLD,weights=[.1,.9],bootstrap=1500,
              rows=rows,selected=winner(rows))
    LOCK.with_suffix(".tmp").write_text(json.dumps(plan,indent=2))
    LOCK.with_suffix(".tmp").replace(LOCK)
    print("Выбор по CV:",plan["selected"],flush=True)
    return plan

def control():
    plan=json.loads(LOCK.read_text())
    rows=plan["rows"]
    for row in rows:
        name=row["experiment"]
        if name in EXPERIMENTS:
            features(name,[4])
            if not (ROOT/f"pred-{name}-4.pkl").exists():
                predict_round(name,[4])
        record(row,4,*evaluate(name,4))
        pd.DataFrame(rows).to_csv(RESULTS,index=False)
        gc.collect()
    print(pd.DataFrame(rows)[["experiment","day2","day3","cv","delta_cv","day4","delta4","decision"]]
          .to_string(index=False,float_format=lambda v:f"{v:.9f}"),flush=True)

def submit(data):
    # Отбор читается из неизменяемого решения CV. Метрика дня 4 сюда не передаётся.
    plan=json.loads(LOCK.read_text())
    name=winner(plan["rows"])
    if plan["selected"]!=name or plan["days"]!=[2,3] or plan["threshold_strict"]!=THRESHOLD:
        raise ValueError("Неверный файл отбора")
    if name is None:
        print("Порог не пройден. TXT не создаётся, оставляем E12.")
        return
    if not all((WORK/f"test-{d}.pkl").exists() for d in TEST):
        make_test()
    if not all((WORK/f"E8_all-{d}.pkl").exists() for d in TEST):
        e8("E8_all",TEST)
    features(name,TEST)
    predict_round(name,TEST)
    output=Path("candidates")/name
    output.mkdir(exist_ok=True,parents=True)
    filename=f"ensemble-{name.lower()}-top10.txt"
    with TemporaryDirectory(dir=output) as tmp:
        from ranking.pack_submission import align_predictions
        tmp=Path(tmp)
        keys=pd.read_csv(data/"sample_submission.csv",usecols=KEY,dtype=dict.fromkeys(KEY,"string"))
        pred=pd.concat([pd.read_pickle(ROOT/f"pred-{name}-{d}.pkl") for d in TEST],ignore_index=True)
        csv=tmp/"submission.csv"
        txt=tmp/filename
        align_predictions(keys,pred).to_csv(csv,index=False)
        del keys,pred
        gc.collect()
        subprocess.run([sys.executable,"-m", "ranking.pack_submission",str(csv),"--candidates",
                        str(data/"test.csv.gz"),"--output",str(txt)],check=True)
        subprocess.run([sys.executable,"-m", "ranking.verify","--data",str(data),"--submission",str(csv),
                        "--packed",str(txt)],check=True)
        csv.replace(output/csv.name)
        txt.replace(output/filename)
    print("Проверено",output/filename)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--prepare",action="store_true",help="Подготовка из исходных CSV в новой папке")
    parser.add_argument("--stage",choices=["all","cv","control","submit"],default="all")
    args=parser.parse_args()
    if args.prepare:
        prepare_clean(args.data)
    if args.stage in ("all","cv"):
        freeze()
    if args.stage in ("all","control"):
        control()
    if args.stage in ("all","submit"):
        submit(args.data)
