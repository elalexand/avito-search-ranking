"""E11. Третий ранкер с нормировкой внутри выдачи и подбором весов на CV."""
from ranking.blend import group_info, normalize, mix
import itertools
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRanker, Pool

from experiments.series_base import read, training, cols, KEY, WORK, REPORT, CV, QueryMetric
from experiments.series_eval import predictions, path, passes

FIXED = {"E11_yeti":120,"E11_lambda":140}

def inner_split(days):
    stop=max(days)
    return [d for d in days if d<=stop-2],stop

def cat_pool(frame,names):
    return Pool(frame[names].astype({"category":"int32"}),label=frame.target,
                group_id=group_info(frame)[0],cat_features=["category"],thread_count=4)

def rankfit(kind,f,n_estimators,valid=None):
    names=cols(f,kind=="E11_lambda")
    args={}
    if kind=="E11_yeti":
        rank=CatBoostRanker(loss_function="YetiRank:permutations=5",depth=7,
                iterations=n_estimators,learning_rate=.055,l2_leaf_reg=4,random_seed=42,
                eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
                thread_count=4,one_hot_max_size=255,verbose=False,allow_writing_files=False)
        if valid is not None:
            args=dict(eval_set=cat_pool(valid,names),early_stopping_rounds=25,use_best_model=True)
        rank.fit(cat_pool(f,names),**args)
        return rank,int(rank.tree_count_)
    rank=lgb.LGBMRanker(objective="lambdarank",label_gain=[0,1,2,3],
        lambdarank_truncation_level=13,metric="ndcg",n_estimators=n_estimators,
        num_leaves=31,min_child_samples=160,max_bin=127,reg_lambda=4,learning_rate=.055,
        random_state=42,n_jobs=4,verbosity=-1,force_col_wise=True,deterministic=True)
    if valid is not None:
        args=dict(eval_set=[(valid[names],valid.target)],eval_group=[group_info(valid)[1]],
                  callbacks=[lgb.early_stopping(25,verbose=False,first_metric_only=True)])
    rank.fit(f[names],f.target,group=group_info(f)[1],categorical_feature=["category"],
             eval_at=[10],**args)
    return rank,int(rank.best_iteration_ or n_estimators)

def ranker(kind,days):
    # При финальном обучении день 4 не участвует в подборе числа деревьев.
    inner,stop=inner_split([d for d in days if d<=3])
    n=FIXED[kind]
    if inner:
        _,n=rankfit(kind,training(inner),240,read(stop))
        del _
    print(kind,"train",list(days),"stop",stop if inner else None,"trees",n,flush=True)
    model,_=rankfit(kind,training(days),n)
    return model,n

def rankscore(kind,model,frame):
    names=cols(frame,kind=="E11_lambda")
    if kind=="E11_yeti":
        return model.predict(frame[names].astype({"category":"int32"}),thread_count=4)
    return model.predict(frame[names],num_threads=4)

def matrix(base,third,group):
    return np.array([normalize(v,group) for v in (base.lgb,base.cat,third)])

def grid():
    for a in range(1,9):
        for b in range(1,10-a):
            yield (a/10,b/10,(10-a-b)/10)

def choose_weights(x,metrics,baseline,candidates):
    if set(x)!=set(CV) or set(metrics)!=set(CV) or set(baseline)!=set(CV):
        raise ValueError("Сетка допускает только дни 2 и 3")
    rows=[]
    for weights in candidates:
        delta=[metrics[d].per_search(mix(x[d],weights)).to_numpy()-baseline[d] for d in CV]
        pooled=np.concatenate(delta).mean()
        a,b=(arr.mean() for arr in delta)
        rows.append(dict(weights=list(weights),delta2=a,delta3=b,delta_cv=pooled,
                         eligible=passes(a,b,pooled)))
    best=max(rows,key=lambda r:(r["eligible"],r["delta_cv"]))
    return best["weights"],rows

def run_rank(kind,days,weights=None):
    matrices,metrics,baseline,trees={},{},{},{}
    for d in days:
        base=predictions("E5",d)
        valid=read(d)
        metric=QueryMetric(valid)
        file=WORK/f"{kind}-raw-{d}.npz"
        if not file.exists():
            model,n=ranker(kind,range(d-1))
            np.savez(file,pred=rankscore(kind,model,valid),trees=n)
            del model
        with np.load(file) as z:
            matrices[d]=matrix(base,z["pred"],metric.group)
            trees[d]=int(z["trees"])
        metrics[d]=metric
        baseline[d]=metric.per_search(base.score).to_numpy()
    if weights is None:
        weights,rows=choose_weights(matrices,metrics,baseline,grid())
        pd.DataFrame(rows).to_csv(REPORT/f"{kind}_grid.csv",index=False)
    for d in days:
        p=read(d)[KEY].assign(score=mix(matrices[d],weights))
        p.to_pickle(path(kind,d))
    return weights,trees
