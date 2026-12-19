import numpy as np
from scipy.special import expit


def score_model(model, matrix):
    values = np.asarray(matrix,float)
    valid = np.isfinite(values)
    family = model['family']
    if family in ('single','and','or'):
        scores = expit((values-np.asarray(model['centers']))/np.asarray(model['scales'])*np.asarray(model['directions']))
        result = np.min(scores,axis=1) if family=='and' else np.max(scores,axis=1)
        result[~valid.all(axis=1)]=np.nan
    else:
        scaled = (np.where(valid,values,model['impute'])-model['mean'])/model['scale']
        if family=='logistic':
            result=expit(scaled@np.asarray(model['coef'])+model['intercept'])
        else:
            def tree_score(row):
                node=0
                while model['left'][node]!=-1:
                    node=model['left'][node] if row[model['split'][node]]<=model['threshold'][node] else model['right'][node]
                return model['value'][node]
            result=np.array([tree_score(row) for row in scaled])
        result[~valid.any(axis=1)]=np.nan
    pred=np.where(np.isfinite(result),result>=model['cut'],np.nan)
    return result,pred
