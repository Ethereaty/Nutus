import numpy as np
from scipy.special import expit
from model_core import score_model
LABELS=("sideStand","overlap","writhing")
def predict(row,registry):
    answer={'window_id':row.get('J1'),'version':registry['version'],'labels':{}}
    for name in LABELS:
        model=registry['models'].get(name)
        if not model:
            answer['labels'][name]={'probability':None,'decision':'不可判','status':'未建立'}
            continue
        missing=set(model['features'])-set(row)
        if missing:raise ValueError(f'feature columns absent: {sorted(missing)}')
        vector=np.array([[float(row[f]) if row[f] not in (None,'') else np.nan for f in model['features']]])
        prob,pred=score_model(model,vector)
        answer['labels'][name]={'probability':float(prob[0]) if np.isfinite(prob[0]) else None,'decision':('有' if name=='localMotion' else '是') if pred[0]==1 else ('无' if name=='localMotion' else '否') if pred[0]==0 else '不可判','status':'固定模型' if np.isfinite(prob[0]) else '特征缺测'}
    return answer
def curl(row,model):
    margins=[float(row[key])-cut for key,cut in zip(model['features'],model['cuts']) if row[key] not in ('',None) and np.isfinite(float(row[key]))]; margin=max(margins,default=None)
    return dict(score=float(expit(margin/90)) if margins else None,decision=('是' if margin>=0 else '否') if margins else '不可判',status='固定模型' if margins else '特征缺测')
