import numpy as np
import warnings, itertools
from scipy.special import expit
from scipy.optimize import minimize
from functools import lru_cache
SEED=20261204
REFS=('一致','A','B')
MODELS=('ABC','ABCD','D','B','BC')
EXTRA={'ABC全列':'ABC','ABCD全列':'ABCD'}
NAMES={'curl':'卷曲','overlap':'自我重叠','sideStand':'侧立候选','contraction':'纵向收缩','writhing':'快速扭动','localMotion':'局部运动（低净移）','wall':'贴壁（环境）','overlapMotion':'重叠时剧烈形变','translation':'重叠时平移'}
AB={'A':'net path speed50 speed90 turn90','B':'B','C':'end_hi end_lo middle offset spread fraction fraction90'}
D={'curl':'bend_evidence angle new_Q_min curv90 axis_missing','overlap':'new_S_min new_hole_fraction_max new_defect_depth_max relative_S_min axis_missing','sideStand':'relative_W_median relative_A_median new_R_min new_W_drop','contraction':'new_L_drop relative_L_min new_A_drop length_ratio','writhing':'end_shift new_B_reversals new_iou_max curv90','localMotion':'new_iou_median new_A_speed_med end_shift','wall':'new_S_min new_R_median curv50 end_shift','overlapMotion':'new_iou_max end_shift new_A_speed_med curv90','translation':'end_shift new_iou_median'}
POSITIVES={'是','有','贴壁','剧烈形变'};NEGATIVES={'否','无','离壁','常规位移'}
NAMES['localMotionAll']='局部运动（全层补充）'
D['localMotionAll']=D['localMotion']
def num(val):return float(val) if val not in ('',None) else np.nan

def label(val):return 1 if val in POSITIVES else 0 if val in NEGATIVES else -1

def eligible(row,tag,ref,scope=True):return row[tag+'_'+ref]!='不适用' and (not scope or tag!='localMotion' or row['net']<=.25)

def counts(rows,tag,ref):
    vals=np.array([label(r[tag+'_'+ref]) for r in rows],int);return dict(n=len(rows),animals=len({r['animal'] for r in rows}),groups=len({r['group'] for r in rows}),pos=int(sum(vals==1)),neg=int(sum(vals==0)),excluded=int(sum(vals<0)),disagree=sum(r[tag+'_'+ref]=='分歧' for r in rows),animals_pos=len({r['animal'] for r,v in zip(rows,vals) if v==1}),groups_pos=len({r['group'] for r,v in zip(rows,vals) if v==1}))

def weights(animals,y):
    key=animals*2+y;w=1/np.bincount(key)[key];return w/np.bincount(y,weights=w,minlength=2)[y]*len(y)/2

def project(matrix,train,count):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); imp=np.nan_to_num(np.nanmedian(matrix[train],axis=0))
    filled=np.where(np.isfinite(matrix),matrix,imp);center=filled[train].mean(0);sd=filled[train].std(0);sd[sd<1e-10]=1;z=(filled-center)/sd;_,sv,axes=np.linalg.svd(z[train],full_matrices=False);axes=axes[:min(count,sum(sv>1e-8))];pc=z@axes.T;scale=pc[train].std(0);pc/=scale
    return pc,dict(impute=imp.tolist(),mean=center.tolist(),sd=sd.tolist(),axes=axes.tolist(),pc_sd=scale.tolist())

def logistic(matrix,y,w,strength):
    design=np.column_stack((np.ones(len(y)),matrix)); beta=np.zeros(design.shape[1]);pen=np.diag([0]+[1/strength]*matrix.shape[1]);
    for _ in range(40):
        prob=expit(design@beta); grad=design.T@(w*(prob-y))+pen@beta;hess=(design.T*(w*prob*(1-prob)))@design+pen;step=np.linalg.solve(hess,grad);beta-=step
        if max(abs(step))<1e-9:break
    assert max(abs(design.T@(w*(expit(design@beta)-y))+pen@beta))<1e-6;return beta

def cutoff(scores,y,w):
    levels=np.unique(scores); ts=np.r_[0,(levels[1:]+levels[:-1])/2,1]; acc=(((scores[:,None]>=ts)==y[:,None])*w[:,None]).sum(0)/w.sum(); win=np.flatnonzero(acc>=acc.max()-1e-12); j=min(win,key=lambda k:(abs(ts[k]-.5),ts[k]));return float(acc[j]),float(ts[j])

def metrics(y,animals,groups,scores,hit):
    w=weights(animals,y);pos=y==1; first=w[pos]; second=w[~pos]; posg=groups[pos]; negg=groups[~pos];gs=int(groups.max())+1;pair=first[:,None]*second;idx=(posg[:,None]*gs+negg).ravel(); rank=(scores[pos,None]>scores[~pos]).astype(float)+.5*(scores[pos,None]==scores[~pos]);matrix=np.bincount(idx,weights=(rank*pair).ravel(),minlength=gs**2).reshape(gs,gs); boot=np.vstack((np.ones(gs),draws(gs)));wp=np.bincount(posg,weights=first,minlength=gs);wn=np.bincount(negg,weights=second,minlength=gs)
    with np.errstate(invalid='ignore',divide='ignore'):
        auc=((boot@matrix)*boot).sum(1)/((boot@wp)*(boot@wn));ba=.5*((boot@np.bincount(posg,weights=first*hit[pos],minlength=gs))/(boot@wp)+(boot@np.bincount(negg,weights=second*(1-hit[~pos]),minlength=gs))/(boot@wn))
    return {'AUC':auc,'BA':ba}

@lru_cache(None)
def draws(size):return np.random.default_rng(SEED).multinomial(size,np.ones(size)/size,2000)

def summary(array):
    boot=array[1:];ci=np.nanpercentile(boot,[2.5,97.5]) if np.any(np.isfinite(boot)) else [np.nan]*2;return [array[0],*ci,sum(np.isfinite(boot))]

def fit_task(data,tag,ref):
    scope=[r for r in data if eligible(r,tag,ref)]; total=counts(scope,tag,ref);rows=[r for r in scope if label(r[tag+'_'+ref])>=0]; y=np.array([label(r[tag+'_'+ref]) for r in rows]);animals=np.unique([r['animal'] for r in rows],return_inverse=True)[1]; labels,groups=np.unique([r['group'] for r in rows],return_inverse=True); gs=len(labels);out=[];pred=[];frozen={}; base=dict(tag=tag,ref=ref,**total,used=len(rows),used_animals=len(set(animals)),used_groups=gs)
    if total['pos']<8 or min(total['pos'],total['neg'])<2 or min(len(set(groups[y==v])) for v in (0,1))<3:return [dict(**base,model='不可估')],pred,frozen,[]
    fields={key:val.split() for key,val in {**AB,'D':D[tag]}.items()}; mats={key:np.array([[r[f] for f in fs] for r in rows]) for key,fs in fields.items()}; strengths=(.1,1.); audit=[]
    @lru_cache(None)
    def trained(exclude):
        tr=~np.isin(groups,exclude); minority=min(np.bincount(y[tr],minlength=2));assert minority>=1;w=weights(animals[tr],y[tr]);blocks={};desc={}
        for key in fields:
            blocks[key],desc[key]=project(mats[key],tr,1+int(minority>=20 and key!='B')); desc[key]['fields']=fields[key]
        result={}
        for name in MODELS:
            xx=np.column_stack([blocks[k] for k in name]);res=[]
            for c in strengths:
                beta=logistic(xx[tr],y[tr],w,c);res.append((expit(beta[0]+xx@beta[1:]),beta.tolist()))
            result[name]=res
        for name,order in EXTRA.items():
            xx=np.column_stack([(np.where(np.isfinite(mats[k]),mats[k],desc[k]['impute'])-desc[k]['mean'])/desc[k]['sd'] for k in order]);res=[]
            for c in strengths:
                beta=logistic(xx[tr],y[tr],w,c);res.append((expit(beta[0]+xx@beta[1:]),beta.tolist()))
            result[name]=res
        return result,desc
    names=(*MODELS,*EXTRA);scores={k:np.full(len(rows),np.nan) for k in names}; hits={k:np.full(len(rows),-1) for k in names}
    for outer in [*range(gs),-1]:
        exc=(outer,) if outer>=0 else ();train=groups!=outer; w=weights(animals[train],y[train]); result,desc=trained(exc);inner={k:np.zeros((len(rows),2)) for k in names}
        for other in range(gs):
            if other==outer:continue
            test=groups==other;pair,_=trained(tuple(sorted((*exc,other))))
            for name in names:inner[name][test]=np.stack([entry[0][test] for entry in pair[name]],axis=1)
        for name in names:
            choices=[cutoff(inner[name][train,i],y[train],w) for i in range(2)];best=int(choices[1][0]>choices[0][0]+1e-12);acc,cut=choices[best];sc,beta=result[name][best]; audit.append(dict(tag=tag,ref=ref,model=name,held=labels[outer] if outer>=0 else '全发现批重拟合',train_groups=gs-(outer>=0),C=strengths[best],cut=cut,inner_BA=acc,dim=len(beta)-1))
            if outer<0:
                if name not in EXTRA:frozen[name]=dict(blocks={k:desc[k] for k in name},order=name,beta=beta,C=strengths[best],cut=cut)
            else:
                test=~train;scores[name][test]=sc[test];hits[name][test]=sc[test]>=cut
                for idx in np.flatnonzero(test):pred.append(dict(tag=tag,ref=ref,model=name,J1=rows[idx]['J1'],group=labels[outer],animal=rows[idx]['animal'],y=y[idx],score=sc[idx],cut=cut,hit=hits[name][idx]))
    results={k:metrics(y,animals,groups,scores[k],hits[k]) for k in names};results['Δ']={metric:results['ABCD'][metric]-results['ABC'][metric] for metric in ('AUC','BA')};results['Δ全列']={metric:results['ABCD全列'][metric]-results['ABC全列'][metric] for metric in ('AUC','BA')}
    for name,stats in results.items():
        rec=dict(**base,model=name)
        for metric,vals in stats.items():rec.update({metric+suffix:value for suffix,value in zip(('','_lo','_hi','_valid'),summary(vals))})
        out.append(rec)
    trained.cache_clear();return out,pred,frozen,audit
