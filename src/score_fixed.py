import numpy as np
from scipy.special import expit


def score(window,model):
    blocks=[]
    for name in model['order']:
        spec=model['blocks'][name]
        vec=np.array([float(window[k]) if window[k] not in ('',None) else np.nan for k in spec['fields']]);scaled=(np.where(np.isfinite(vec),vec,spec['impute'])-spec['mean'])/spec['sd'];axes=np.asarray(spec['axes'])
        if axes.size:blocks.extend((axes@scaled)/spec['pc_sd'])
    beta=model['beta'];value=float(expit(beta[0]+np.dot(blocks,beta[1:])));return value,int(value>=model['cut'])
