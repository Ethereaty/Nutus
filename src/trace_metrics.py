import numpy as np
def sample(p,n=50):
    arc=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    return np.stack([np.interp(np.linspace(0,arc[-1],n),arc,v) for v in p.T],1)
def length(p):return np.linalg.norm(np.diff(p,axis=0),axis=1).sum()

def ang(p,a=0,b=1):
    arc=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()];q=np.column_stack([np.interp(np.linspace(a,b,11)*arc[-1],arc,x) for x in p.T]);v=np.diff(q,axis=0)
    if np.min(np.linalg.norm(v,axis=1))<1e-7:return np.nan
    theta=np.unwrap(np.arctan2(v[:,1],v[:,0]));return abs(np.rad2deg(theta[-1]-theta[0]))

def errors(a,b,scale):
    p,q=sample(a),sample(b)
    ds=min([np.linalg.norm(p-v,axis=1) for v in (q,q[::-1])],key=np.mean)
    L,K=length(a),length(b)
    return dict(length_mm=abs(L-K)*scale,length_frac=abs(L-K)/L,turn_deg=abs(ang(a)-ang(b)),interior_turn_deg=abs(ang(a,.05,.95)-ang(b,.05,.95)),Q_error=abs(np.linalg.norm(a[-1]-a[0])/L-np.linalg.norm(b[-1]-b[0])/K),point_mm=ds.mean()*scale,point_frac=ds.mean()/L,endpoint_mm=ds[[0,-1]].mean()*scale)
