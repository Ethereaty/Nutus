from itertools import groupby
import cv2
import numpy as np
from scipy.spatial.distance import cdist

from bend import geometry, angles
def turns(points):
    chords = np.diff(points, axis=0)
    direction = np.arctan2(chords[:,1], chords[:,0])
    return np.rad2deg(np.diff(np.unwrap(direction)))


def measure(mask, ratio):
    body, reason = geometry(mask)
    bend = total = np.nan
    if body is not None:
        try: bend, total, _ = angles(body['path'])
        except ValueError: body = None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours)!=1 or len(contours[0])<7: return bend,total,None
    ring = contours[0][:,0,:]; ring=np.vstack([ring,ring[0]])
    arc=np.r_[0,np.linalg.norm(np.diff(ring,axis=0),axis=1).cumsum()]
    points=np.column_stack([np.interp(np.arange(128)*arc[-1]/128,arc,col) for col in ring.T])
    ends=np.unravel_index(cdist(points,points).argmax(),(128,128))
    if body is not None: ends=cdist(body['path'][[0,-1]],points).argmin(axis=1)
    first,last=sorted(ends); sections=[np.arange(first+11,last-10),np.arange(last+11,first+128-10)%128]
    fallback=min(map(len,sections))<7 or (body is None and (ratio>=.75 or reason=='轮廓有孔'))
    if fallback:
        smooth=sum(np.roll(points,offset,axis=0) for offset in range(-2,3))/5
        curve=turns(np.vstack([smooth,smooth[:2]])); signs=np.where(abs(curve)<1e-9,0,np.sign(curve)); start=next((idx for idx in range(128) if signs[idx]!=signs[idx-1]),0)
        runs=[np.array(list(run)) for sign,run in groupby(np.roll(np.arange(128),-start),key=lambda idx:signs[idx]) if sign]; curves=[curve[max(runs,key=lambda run:(len(run),abs(curve[run].sum())))]] if runs else []
    else:
        curves=[turns(np.column_stack([np.convolve(col,np.ones(5)/5,'valid') for col in points[segment].T])) for segment in sections]
    if not curves:return bend,total,None
    chosen=max(curves,key=lambda seq:abs(seq.sum())); angle=abs(chosen.sum()); mass=abs(chosen).sum(); same=(1+angle/mass)/2 if mass else 1.
    return bend,total,(angle,same,fallback,curves,points,sections)


