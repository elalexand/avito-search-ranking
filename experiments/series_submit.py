"""Финальная сборка одного победителя по зафиксированным результатам CV."""
import argparse
import gc
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from experiments.series_base import KEY, WORK, REPORT, DAYS, TEST, read, score, training, fit
from ranking.data import make_test, e8
from experiments.series_eval import BLOCKS,RANKS,passes
from experiments.series_selection import LOCK
from experiments.series_rank import ranker,rankscore,normalize,mix,matrix,group_info
from experiments.series_text import build

def selected(plan):
    ok=[r for r in plan["rows"] if r["decision"]=="accepted" and
        passes(r["delta2"],r["delta3"],r["delta_cv"])]
    winner=max(ok,key=lambda r:r["delta_cv"])["experiment"] if ok else None
    if winner!=plan["selected"] or plan["days"]!=[2,3]:
        raise ValueError("Проверьте зафиксированный отбор")
    return winner

def part(name,d):
    return WORK/f"final-{name}-{d}.pkl"

def predict_reg(name):
    blocks=[name] if name in BLOCKS else []
    if name.startswith("E8"):
        e8(name,TEST)
    if name in ("E9","E10"):
        build(name,TEST)
    print("Обучение",name, "на днях 0–4",flush=True)
    models=fit(training(DAYS,blocks))
    for d in TEST:
        frame=read(d,blocks)
        score(models,frame).to_pickle(part(name,d))
        print("Прогноз",name,d,flush=True)

def existing_e5():
    """Для E12 можно использовать уже обученный на днях 0–4 прогноз E5."""
    original=Path("candidates/E5/submission.csv")
    if not original.is_file():
        return False
    with original.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    if checksum!="6b1c400262564383838c936d89dd92dc32ac3b2e1fcdc2e10bb5442d9ec43700":
        return False
    pred=pd.read_csv(original,dtype=dict.fromkeys(KEY,"string"),float_precision="round_trip")
    if pred.duplicated(KEY).any() or not np.isfinite(pred.score).all():
        raise ValueError("Повреждён прогноз E5")
    index=pred.set_index(KEY).score
    size=0
    for d in TEST:
        frame=read(d)[KEY]
        values=index.reindex(pd.MultiIndex.from_frame(frame)).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Пары E5 не совпадают с тестом")
        frame.assign(score=values).to_pickle(part("E5",d))
        size+=len(values)
    if size!=len(pred):
        raise ValueError("Число пар E5 не совпадает с тестом")
    print("Использован проверенный прогноз E5 дней 0–4",size,flush=True)
    return True

def generate(data):
    plan=json.loads(LOCK.read_text())
    name=selected(plan)
    if name is None:
        print("Ничего не прошло порог")
        return
    cfg=plan["config"]
    members=cfg["E12"]["members"] if name=="E12" else [name]
    if not all((WORK/f"test-{d}.pkl").exists() for d in TEST):
        make_test()
    required=list(members)
    if any(k in RANKS for k in members) and "E5" not in members:
        required.insert(0,"E5")
    for k in required:
        if k in BLOCKS or k=="E5":
            if not all(part(k,d).exists() for d in TEST):
                if k=="E5" and not any(m in RANKS for m in members) and existing_e5():
                    continue
                predict_reg(k)
                gc.collect()
    for k in members:
        if k not in RANKS:
            continue
        model,_=ranker(k,DAYS)
        for d in TEST:
            frame=read(d)
            base=pd.read_pickle(part("E5",d))
            x=matrix(base,rankscore(k,model,frame),group_info(frame)[0])
            frame[KEY].assign(score=mix(x,cfg[k]["weights"])).to_pickle(part(k,d))
        del model
    output=Path("candidates")/name
    output.mkdir(exist_ok=True,parents=True)
    txt="ensemble-"+name.lower().replace("_","-")+"-top10.txt"
    with TemporaryDirectory(dir=output) as tmp:
        stage=Path(tmp)
        csv=stage/"submission.csv"
        for i,d in enumerate(TEST):
            frame=read(d)
            parts=[pd.read_pickle(part(k,d)) for k in members]
            if any(not frame[KEY].equals(p[KEY]) for p in parts):
                raise ValueError("Ключи прогноза не совпали")
            if name=="E12":
                group=group_info(frame)[0]
                scores=mix([normalize(p.score,group) for p in parts],cfg[name]["weights"])
            else:
                scores=parts[0].score.to_numpy()
            frame[KEY].assign(score=scores).to_csv(stage/"parts.csv",index=False,mode="a",header=i==0)
        del frame,parts
        from ranking.pack_submission import align_predictions
        types=dict.fromkeys(KEY,"string")
        template=pd.read_csv(data/"sample_submission.csv",usecols=KEY,dtype=types)
        pred=pd.read_csv(stage/"parts.csv",dtype=types,float_precision="round_trip")
        align_predictions(template,pred).to_csv(csv,index=False)
        del pred,template
        gc.collect()
        subprocess.run([sys.executable,"-m", "ranking.pack_submission",str(csv),"--candidates",
                        str(data/"test.csv.gz"),"--output",str(stage/txt)],check=True)
        subprocess.run([sys.executable,"-m", "ranking.verify","--data",str(data),"--submission",
                        str(csv),"--packed",str(stage/txt)],check=True)
        csv.replace(output/csv.name)
        (stage/txt).replace(output/txt)
    print("Проверено",output/txt,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    generate(ap.parse_args().data)
