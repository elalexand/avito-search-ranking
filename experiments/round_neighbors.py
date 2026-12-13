"""E14. Локальный TF-IDF только по заголовкам одной выдачи."""
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .round_features import inputs, save_block

COLUMNS=("neighbor_price_ratio","neighbor_pctr_gap","neighbor_age_rank","mean_title_cosine")

def similarities(titles):
    """Сглаженный IDF как в sklearn. L2-нормировка каждого блока и общей строки."""
    n=len(titles)
    vocab={}
    ptr=[0]
    indices=[]
    values=[]
    char=[]
    for t in titles:
        words=Counter(t.split())
        grams=Counter(t[i:i+k] for k in (3,4,5) for i in range(len(t)-k+1))
        for is_char,counter in enumerate((words,grams)):
            for term,count in counter.items():
                key=(is_char,term)
                indices.append(vocab.setdefault(key,len(vocab)))
                values.append(count)
                char.append(is_char)
        ptr.append(len(indices))
    if not indices:
        return np.zeros((n,n))
    indices=np.asarray(indices,np.int32)
    row=np.repeat(np.arange(n),np.diff(ptr))
    df=np.bincount(indices)
    tfidf=np.asarray(values,dtype=float)*(1+np.log((n+1)/(1+df[indices])))
    code=2*row+np.asarray(char)
    squares=np.bincount(code,weights=tfidf**2,minlength=2*n)
    blocks=(squares.reshape(n,2)>0).sum(axis=1)
    tfidf/=np.sqrt(squares[code]*blocks[row])
    mat=csr_matrix((tfidf,indices,ptr),shape=(n,len(vocab)))
    return np.clip((mat@mat.T).toarray(),0.,1.)

def neighbors(titles,prices,pctr,age):
    # Внутри группы item_id предварительно отсортированы лексикографически.
    n=len(titles)
    if n<2:
        return np.full((n,4),np.nan)
    sim=similarities(titles)
    np.fill_diagonal(sim,0.)
    typical=sim.sum(axis=1)/(n-1)
    np.fill_diagonal(sim,-np.inf)
    # При равном сходстве выше лексикографически меньший item_id.
    ids=np.argsort(-sim,axis=1,kind="stable")[:,:min(n-1,5)]
    median=np.median(prices[ids],axis=1)
    ratio=np.divide(prices,median,out=np.full(n,np.nan),where=median>0)
    gap=pctr-pctr[ids].max(axis=1)
    rank=1+(age[ids]<age[:,None]).sum(axis=1)+.5*(age[ids]==age[:,None]).sum(axis=1)
    return np.column_stack((ratio,gap,rank,typical))

def transform(f):
    out=np.empty((len(f),4),dtype=np.float32)
    title=f.norm.tolist()
    price=f.price.to_numpy(dtype=float)
    pctr=f.pctr.to_numpy(dtype=float)
    age=f.item_age_days.to_numpy(dtype=float)
    item=f.item_id.to_numpy()
    for ix in f.groupby("search_id",sort=False).indices.values():
        idx=ix[np.argsort(item[ix],kind="stable")]
        out[idx]=neighbors([title[j] for j in idx],price[idx],pctr[idx],age[idx])
    return pd.DataFrame(out,columns=COLUMNS)

def build_e14(days):
    for day in days:
        f=inputs(day)
        x=transform(f)
        save_block("E14",day,f,x)
        print("E14",day,len(f),"пропуски",x.isna().sum().tolist(),flush=True)
        del f,x
