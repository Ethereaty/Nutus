"""Geometry functions from MotionLab centering.py and morphometry/pipeline.py."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

def centerline_midpoint(contour):
    x,y,w,h=cv2.boundingRect(contour)
    mask=np.zeros((h+4,w+4),np.uint8)
    shifted=contour-np.array([[[x-2,y-2]]])
    cv2.drawContours(mask,[shifted],-1,1,-1)
    sk=skeletonize(mask.astype(bool))
    points=np.column_stack(np.nonzero(sk))
    if len(points)<5:return None
    lookup={tuple(p):i for i,p in enumerate(points)}
    edges=[];cols=[];weights=[]
    for i,(yy,xx) in enumerate(points):
        for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
            j=lookup.get((yy+dy,xx+dx))
            if j is None:continue
            # Avoid artificial triangles at right-angle pixel corners.
            if dy and dx and ((yy+dy,xx) in lookup or (yy,xx+dx) in lookup):continue
            weight=float(np.hypot(dy,dx))
            edges.extend([i,j]);cols.extend([j,i]);weights.extend([weight,weight])
    graph=csr_matrix((weights,(edges,cols)),shape=(len(points),len(points)))
    ends=np.flatnonzero(np.diff(graph.indptr)==1)
    if len(ends)<2 or len(ends)>12:return None
    distances,pred=dijkstra(graph,directed=False,indices=ends,return_predecessors=True)
    endpoint_distances=distances[:,ends]
    if not np.all(np.isfinite(endpoint_distances)):return None
    a,b=np.unravel_index(np.argmax(endpoint_distances),endpoint_distances.shape)
    start=int(ends[a]);node=int(ends[b]);path=[node]
    while node!=start:
        node=int(pred[a,node])
        if node<0 or len(path)>len(points):return None
        path.append(node)
    coverage=len(path)/len(points)
    if coverage<.85:return None
    xy=points[path,::-1].astype(float)+[x-2,y-2]
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    half=lengths[-1]/2
    k=int(np.searchsorted(lengths,half));alpha=(half-lengths[k-1])/(lengths[k]-lengths[k-1])
    middle=xy[k-1]*(1-alpha)+xy[k]*alpha
    if cv2.pointPolygonTest(contour,tuple(middle),False)<0:return None
    return dict(x=float(middle[0]),y=float(middle[1]),path=xy,
                coverage=float(coverage),endpoints=int(len(ends)))

def mask_geometry(mask):
    cs,_=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs:return None
    co=max(cs,key=cv2.contourArea);body=centerline_midpoint(co)
    if body is None:return None
    path=body['path'];path=gaussian_filter1d(path,1.2,axis=0,mode='nearest')
    # Extend skeleton endpoints to the mask border, since medial endpoints stop short.
    def extend(p,q):
        v=p-q;v/=max(1e-8,np.linalg.norm(v));last=p.copy()
        for d in np.arange(.5,80,.5):
            x,y=p+v*d;ix,iy=int(round(x)),int(round(y))
            if not(0<=iy<mask.shape[0] and 0<=ix<mask.shape[1]) or not mask[iy,ix]:break
            last=np.array([x,y])
        return last
    k=min(10,len(path)-1);path=np.vstack([extend(path[0],path[k]),path,extend(path[-1],path[-k-1])])
    length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum());area=int(np.count_nonzero(mask))
    return dict(length_px=length,area_px=area,perimeter_px=float(cv2.arcLength(co,True)),
                straightness=float(np.linalg.norm(path[-1]-path[0])/length),elongation=length**2/area,
                coverage=body['coverage'],endpoints=body['endpoints'],path=path,contour=co)
