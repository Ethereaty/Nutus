from collections import defaultdict
import numpy as np

def weight(row,weighted):
    return int(row['N']) if weighted else 1

def paired_auc(rows,weighted=False,seed=20261201):
    groups=sorted({r['group'] for r in rows}); ix={g:i for i,g in enumerate(groups)}
    by=defaultdict(list)
    for r in rows:by[r['localMotion'],r['animal']].append(r)
    shape=(len(groups),len(groups))
    wins=[np.zeros(shape) for _ in range(2)];den=np.zeros(shape)
    for (a,_),pos in by.items():
        if a!='有':continue
        for (b,_),neg in by.items():
            if b!='无':continue
            cell=(ix[pos[0]['group']],ix[neg[0]['group']])
            den[cell]+=1
            total=sum(weight(r,weighted) for r in pos)*sum(weight(r,weighted) for r in neg)
            for p in pos:
                for n in neg:
                    v=weight(p,weighted)*weight(n,weighted)/total
                    for i,field in enumerate(('centroid_probability','augmented_probability')):
                        wins[i][cell]+=v*((p[field]>n[field])+.5*(p[field]==n[field]))
    assert den.sum()>0
    mult=np.random.default_rng(seed).multinomial(len(groups), [1/len(groups)]*len(groups), size=2000)
    reps=lambda mat:((mult @ mat)*mult).sum(1)
    denom=reps(den);mask=denom>0
    result={}
    for field,mat in zip(('centroid','augmented','delta'),[*wins,wins[1]-wins[0]]):
        boot=reps(mat)[mask]/denom[mask]
        result[field]={'estimate':float(mat.sum()/den.sum()),'ci95':np.percentile(boot,[2.5,97.5]).tolist() if len(boot)>=2 else None,'valid_replicates':len(boot)}
    return result
