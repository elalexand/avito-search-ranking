"""Фиксируем состав и веса по CV прежде, чем рассчитывать контроль на дне 4."""
import argparse
import itertools
import json
import gc

import numpy as np
import pandas as pd

from experiments.series_base import WORK, REPORT, CV, KEY, read, QueryMetric
from experiments.series_eval import BLOCKS, RANKS, NAMES, path, predictions, evaluate, report, run_block
from experiments.series_rank import run_rank, normalize, mix, choose_weights

LOCK=REPORT/"series_selection.json"
COUNTS={"E5":(62,60,0),"E8_all":(72,70,0),"E8_past":(72,70,0),
        "E9":(68,66,0),"E10":(63,61,0),"E11_yeti":(62,60,60),"E11_lambda":(62,60,62)}

def row(name,weights=None):
    n=COUNTS.get(name,(None,None,None))
    result=dict(experiment=name,lgb_features=n[0],cat_features=n[1],third_features=n[2],
                blend=json.dumps(weights) if weights else "0.5/0.5")
    if name in COUNTS:
        result["features_unique"] = max(n)
        for d in (2,3,4):
            cold = (name in ("E9","E10") and d < 4) or (name=="E8_past" and d==2)
            result[f"features_used_day{d}"] = 62 if cold else max(n)
    result.update(evaluate(name,CV))
    return result

def simplex(n):
    # Положительные веса с шагом 0.1, без повторов одиночных моделей.
    for breaks in itertools.combinations(range(1,10),n-1):
        yield tuple((j-i)/10 for i,j in zip((0,)+breaks,breaks+(10,)))

def combine(members,days,weights=None):
    matrices,metrics,baseline={},{},{}
    for d in days:
        m=QueryMetric(read(d))
        metrics[d]=m
        baseline[d]=m.per_search(predictions("E5",d).score).to_numpy()
        matrices[d]=np.array([normalize(predictions(name,d).score,m.group) for name in members])
    if weights is None:
        weights,rows=choose_weights(matrices,metrics,baseline,simplex(len(members)))
        pd.DataFrame(rows).to_csv(REPORT/"E12_grid.csv",index=False)
    for d in days:
        read(d)[KEY].assign(score=mix(matrices[d],weights)).to_pickle(path("E12",d))
    return weights

def freeze():
    if LOCK.exists():
        print("Отбор уже зафиксирован",LOCK)
        return
    rows=[]
    config={}
    for name in NAMES:
        if name in RANKS:
            weights,trees=run_rank(name,CV)
            config[name]=dict(weights=weights,trees=trees)
        rows.append(row(name,config.get(name,{}).get('weights')))
        print(name,rows[-1],flush=True)
        report(rows)
        gc.collect()
    accepted=[r["experiment"] for r in rows if r["decision"]=="accepted"]
    if accepted:
        members=accepted if len(accepted)>1 else ["E5"]+accepted
        weights=combine(members,CV)
        config["E12"]=dict(members=members,weights=weights)
        r=row("E12",weights)
        r.update(blend=json.dumps(config["E12"]),input_scores=len(members),
                 features_unique=len(members),features_used_day2=len(members),
                 features_used_day3=len(members),features_used_day4=len(members))
        rows.append(r)
        print("E12",r,flush=True)
    else:
        rows.append(dict(experiment="E12",decision="skipped"))
    eligible=[r for r in rows if r["decision"]=="accepted"]
    winner=max(eligible,key=lambda r:r["delta_cv"])["experiment"] if eligible else None
    data=dict(days=list(CV),threshold=.001,bootstrap=1500,selected=winner,config=config,rows=rows)
    LOCK.with_suffix(".tmp").write_text(json.dumps(data,ensure_ascii=False,indent=2))
    LOCK.with_suffix(".tmp").replace(LOCK)
    report(rows)
    print("Выбрано по CV",winner,flush=True)

def control():
    data=json.loads(LOCK.read_text())
    rows=data["rows"]
    for r in rows:
        name=r["experiment"]
        if r["decision"]=="skipped":
            continue
        if name in BLOCKS:
            run_block(name,4,[name])
        elif name in RANKS:
            _,trees=run_rank(name,[4],data["config"][name]["weights"])
            r["trees4"]=trees[4]
        elif name=="E12":
            combine(days=[4],**data["config"][name])
        r.update(evaluate(name,[4]))
        print("Контроль",name,r["day4"],r["delta4"],flush=True)
        report(rows)
        gc.collect()
    # Прямая разность двух вариантов E8 — по тем же выдачам.
    from experiments.series_eval import boot
    diffs={}
    for d in (2,3,4):
        m=QueryMetric(read(d))
        a,b=[m.per_search(predictions(k,d).score).to_numpy() for k in BLOCKS[:2]]
        diffs[d]=a-b
    comparison=[]
    for label,days in (("2",[2]),("3",[3]),("CV",CV),("4",[4])):
        parts=[diffs[d] for d in days]
        lo,hi=boot(parts)
        comparison.append(dict(day=label,all_minus_past=np.concatenate(parts).mean(),low95=lo,high95=hi))
    pd.DataFrame(comparison).to_csv(REPORT/"e8_difference.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["freeze","control"])
    args=p.parse_args()
    (freeze if args.step=="freeze" else control)()
