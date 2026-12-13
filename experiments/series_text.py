"""Причинные признаки E9 и E10. Каждая метка используется с задержкой два дня."""
from array import array
from functools import lru_cache
import argparse
import gc

import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize

from ranking.features import tokenize
from experiments.series_base import CACHE, WORK, DAYS, TEST
from ranking.data import positions, block_write

BATCH = 24000
PRIOR = .02
SMOOTH = 30

def causal_stream(state, days, training_loader, score_loader, train_days=DAYS):
    """model.update никогда не видит метки дня d−1 или самого d."""
    used = set()
    for d in sorted(days):
        for t in sorted(train_days):
            if t not in used and t <= d-2:
                for q,titles,y in training_loader(t):
                    state.update(q,titles,y)
                state.finish_day()
                used.add(t)
        parts = [state.transform(q,titles) for q,titles in score_loader(d)]
        yield d,sorted(used),pd.concat(parts,ignore_index=True)

def train_batches(d):
    if d not in DAYS:
        raise ValueError("Метки теста запрещены")
    raw = pd.read_pickle(WORK/f"raw-{d}.pkl")
    full = pd.read_pickle(CACHE/f"train-{d}.pkl")
    y = full.target.to_numpy(copy=True)
    del full
    for i in range(0,len(raw),BATCH):
        part=raw.iloc[i:i+BATCH]
        yield part["query"].fillna("").tolist(),part.norm.tolist(),y[i:i+BATCH]

def score_batches(d):
    idx=positions(d)
    raw=pd.read_pickle(WORK/f"raw-{d}.pkl").iloc[idx]
    for i in range(0,len(raw),BATCH):
        part=raw.iloc[i:i+BATCH]
        yield part["query"].fillna("").tolist(),part.norm.tolist()

@lru_cache(65536)
def terms(q):
    return tuple(dict.fromkeys(tokenize(q)[0]))

def aggregate(keys, y):
    order = np.argsort(keys,kind="stable")
    k=keys[order]
    if len(k)==0:
        return k,np.empty(0,np.int32),np.empty(0,np.int32)
    start=np.r_[0,np.flatnonzero(k[:-1]!=k[1:])+1]
    return k[start],np.diff(np.r_[start,len(k)]).astype("int32"),np.add.reduceat(y[order],start,dtype=np.int32)

def lookup(tables,keys):
    n=np.zeros(len(keys),np.int32)
    total=np.zeros(len(keys),np.int32)
    for k,count,gain in tables:
        if not len(k):
            continue
        p=np.searchsorted(k,keys)
        p[p==len(k)]=0
        ok=k[p]==keys
        n[ok]+=count[p[ok]]
        total[ok]+=gain[p[ok]]
    return n,(total+SMOOTH*PRIOR)/(n+SMOOTH)

class TitlePairs:
    def __init__(self):
        self.words={}
        self.titles=[]
        self.pairs=[]
        self.staging=[]

    def encode(self,queries,titles,learn):
        vocab=self.words
        def token(w):
            return vocab.setdefault(w,len(vocab)+1) if learn else vocab.get(w,0)
        codes=array("Q")
        sizes=array("i")
        last=None
        for q,t in zip(queries,titles):
            if q!=last:
                qids=[token(w)<<32 for w in terms(q)]
                last=q
            tids=[token(w) for w in dict.fromkeys(t.split())]
            sizes.append(len(qids)*len(tids))
            codes.extend(a+b for a in qids for b in tids)
        title_id=pd.util.hash_array(np.asarray(titles,dtype=object))
        return title_id,np.frombuffer(codes,dtype=np.uint64),np.frombuffer(sizes,dtype=np.int32)

    def update(self,q,t,y):
        ids,pairs,sizes=self.encode(q,t,True)
        self.staging.append((ids,pairs,sizes,y))

    def finish_day(self):
        ids,pairs,sizes,y=[np.concatenate(xs) for xs in zip(*self.staging)]
        self.staging.clear()
        self.titles.append(aggregate(ids,y))
        # Сортировка по дню отдельно ограничивает пиковую память.
        self.pairs.append(aggregate(pairs,np.repeat(y,sizes)))

    def transform(self,q,t):
        ids,pairs,sizes=self.encode(q,t,False)
        n,rate=lookup(self.titles,ids)
        pn,pr=lookup(self.pairs,pairs)
        keep=sizes>0
        starts=(np.cumsum(sizes)-sizes)[keep]
        def reduce(v,op,default):
            a=np.full(len(t),default,dtype=float)
            if len(starts):
                a[keep]=op.reduceat(v,starts)
            return a
        return pd.DataFrame(dict(title_past_n=np.log1p(n),title_past_gain=rate,
            pair_sum_log_n=np.log1p(reduce(pn,np.add,0)),
            pair_max_log_n=np.log1p(reduce(pn,np.maximum,0)),
            pair_gain_mean=reduce(pr,np.add,PRIOR)/np.maximum(sizes,1),
            pair_gain_max=reduce(pr,np.maximum,PRIOR))).astype("float32")

def text_features(q,t):
    # Разные префиксы разделяют лексические пространства.
    qw=terms(q)
    tw=tuple(dict.fromkeys(t.split()))
    yield from ("q:"+w for w in qw)
    yield from ("t:"+w for w in tw)
    yield from ("p:"+a+"|"+b for a in qw for b in tw)
    for prefix,text in (("Q"," ".join(qw)),("T",t)):
        for n in (3,4):
            yield from (prefix+text[i:i+n] for i in range(len(text)-n+1))

class HashLogit:
    def __init__(self):
        self.hasher=FeatureHasher(n_features=2**22,input_type="string",dtype=np.float32)
        self.model=SGDClassifier(loss="log_loss",alpha=1e-6,learning_rate="constant",
                                 eta0=.15,random_state=42,shuffle=True)
        self.ready=False

    def matrix(self,q,t):
        return normalize(self.hasher.transform(text_features(a,b) for a,b in zip(q,t)),copy=False)

    def update(self,q,t,y):
        self.model.partial_fit(self.matrix(q,t),(y>0).astype("int32"),classes=np.array([0,1]),
                               sample_weight=np.where(y==3,3.,1.).astype("float32"))
        self.ready=True

    def finish_day(self):
        pass

    def transform(self,q,t):
        score=self.model.predict_proba(self.matrix(q,t))[:,1] if self.ready else np.full(len(q),PRIOR)
        return pd.DataFrame({"text_logit":score.astype("float32")})

def build(name,days):
    state = TitlePairs() if name=="E9" else HashLogit()
    for d,used,features in causal_stream(state,days,train_batches,score_batches):
        block_write(name,d,features)
        print(name,d,"метки",used,"строк",len(features),"уникальные",features.nunique().tolist(),flush=True)
        gc.collect()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["E9","E10"])
    build(p.parse_args().name,DAYS)
