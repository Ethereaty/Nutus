import numpy as np
from legacy_extractor import positive_tracks
from bend import geometry, unpack
from axisfit import recover
def sample(p,n=50):
    arc=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    return np.stack([np.interp(np.linspace(0,arc[-1],n),arc,v) for v in p.T],1)

def pose(t,b):
    if not positive_tracks(t,b):return 4
    if float(t['wall_contact'] or 0)>0 and float(t['wall_ellipse_fraction'] or 0)>0:return 3
    r=float(t['minor'])/float(t['major'])
    return 2 if r>=.45 else 1 if r>=.22 else 0
def features(path):
    delta=np.diff(path,axis=0);arc=np.r_[0,np.linalg.norm(delta,axis=1).cumsum()];L=arc[-1]
    xy=np.stack([np.interp(np.linspace(.05,.95,11)*L,arc,col) for col in path.T],1)
    vec=np.diff(xy,axis=0);turns=np.diff(np.unwrap(np.arctan2(vec[:,1],vec[:,0])))
    if np.min(np.linalg.norm(vec,axis=1))<1e-6:turns[:]=np.nan
    return [L,abs(np.rad2deg(turns.sum())),np.linalg.norm(path[0]-path[-1])/L,0,0],abs(turns)/.09

def sequence(frames,boxes,blob):
    n=len(frames);old=np.full((n,50,2),np.nan,np.float32);v2=old.copy()
    quality=np.zeros(n,np.float32);method=np.zeros(n,np.uint8);ps=np.full(n,4,np.uint8)
    why=np.zeros(n,np.uint8);oldwhy=np.zeros(n,np.uint8);flags=['ok','invalid_tracking','多连通域','轮廓有孔','无可用主骨架','中线越出掩膜','no_recent_prior','quality_rejected']
    measures=np.full((n,5),np.nan,np.float32);curvs=np.full((n,9),np.nan,np.float32)
    center=np.full((n,2),np.nan,np.float32);previous=-100;anchor=-100
    with blob.open('rb') as f:
        for j,(t,b) in enumerate(zip(frames,boxes)):
            ps[j]=pose(t,b)
            if ps[j]==4:
                why[j]=oldwhy[j]=1;previous=anchor=-100;continue
            c=center[j]=[float(t['x']),float(t['y'])];origin=np.array([int(b['x0']),int(b['y0'])])
            m=unpack(b,f)
            if m.sum()!=int(t['area']): raise ValueError(f"Mask area mismatch at frame {j}")
            body,reason=geometry(m);available=body is not None
            if available:
                p=body['path'];p50=sample(p);old[j]=p50+origin
            else:oldwhy[j]=flags.index(reason)
            prior_ok=0<=previous and j-previous<=3 and j-anchor<=90
            suspect=False
            if prior_ok:
                L=measures[previous,0];prior=v2[previous].astype(float)+c-center[previous]-origin
                if available:
                    dist=min(np.linalg.norm(prior-cand,axis=1).mean() for cand in (p50,p50[::-1]))
                    suspect=dist>.14*L or not .75<=body['length_px']/L<=1.30
            if available and not suspect:
                method[j]=1;quality[j]=body['coverage'];anchor=j
            elif prior_ok:
                p,q,source=recover(m,prior,float(L))
                if p is None:
                    why[j]=7;continue
                p50=sample(p);method[j]=3 if 'graph' in source.lower() else 2;quality[j]=q
            else:
                why[j]=6;continue
            v2[j]=p50+origin;measures[j],curvs[j]=features(p);previous=j
    return dict(old=old,v2=v2,quality=quality,method=method,pose=ps,flag=why,old_flag=oldwhy,flags=flags,center=center,measures=measures,curvs=curvs)
