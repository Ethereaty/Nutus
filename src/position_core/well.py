"""Locate the near-circular rim in each 480 x 540 well; reject unsupported fits."""
import cv2
import numpy as np

ANGLES = np.arange(96, dtype=np.float32) * np.float32(2*np.pi/96)
RAYS = np.stack((np.cos(ANGLES), np.sin(ANGLES)),axis=-1)
RADII = np.arange(166, 257, dtype=np.float32)
GRID = np.ascontiguousarray(np.array([239.5,269.5],np.float32) + RAYS[:,None,:]*RADII[None,:,None])


def well_circle(green):
    sample = cv2.remap(green, GRID, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    # A groove has lower intensity than the immediately adjacent liquid on both sides.
    contrast = np.minimum(sample[:,:-8],sample[:,8:]) - sample[:,4:-4]
    coords = GRID[:,4:-4]
    usable = ((coords[:,:,0] > 4) & (coords[:,:,0] < 475) & (coords[:,:,1] > 4) & (coords[:,:,1] < 535))
    contrast[~usable]=-255
    k = np.argmax(contrast,axis=1)
    ii = np.arange(len(RAYS))
    pts = coords[ii,k].astype(float)
    usable = contrast[ii,k]>=2
    for tolerance in (16,8,5,4):
        subset = pts[usable]
        if len(subset)<25:
            return None
        A=np.column_stack((2*subset,np.ones(len(subset))))
        cx,cy,c=np.linalg.lstsq(A,np.sum(subset*subset,axis=1),rcond=None)[0]
        radius = np.sqrt(max(0,c+cx*cx+cy*cy))
        residual=np.abs(np.hypot(pts[:,0]-cx,pts[:,1]-cy)-radius)
        usable=(contrast[ii,k]>=2) & (residual<=tolerance)
    if not 182<=radius<=239 or np.count_nonzero(usable)<32:
        return None
    if min(np.count_nonzero(sector) for sector in np.array_split(usable,4))<3:
        return None
    return cx,cy,radius
