"""Same-frame colour support for a single 3840-by-4320 well (native coordinates)."""
import cv2
import numpy as np
from well import well_circle

LOG = np.log(np.arange(256, dtype=np.float32) + 8)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def has_handling_object(bgr):
    green = cv2.resize(bgr[:,:,1],(240,270),interpolation=cv2.INTER_AREA)
    level = float(np.percentile(green[::8,::8],70))
    mask = cv2.morphologyEx(np.uint8(green < level-16), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for j in range(1,n):
        x,y,w,h,area = stats[j]
        if min(x,y,240-x-w,270-y-h)>4 or max(w,h)<40 or area<170:
            continue
        ys,xs = np.nonzero(labels[y:y+h,x:x+w] == j)
        if np.min(np.hypot(xs+x-119.5,ys+y-134.5))<98:
            return True
    return False


def fields(side):
    bgr = side
    b,g,r = cv2.split(bgr)
    # Spatial medians on a coarse grid estimate local illumination without absorbing a stationary animal.
    tiny = cv2.resize(bgr, (30,34), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(tiny,5), (480,540), interpolation=cv2.INTER_LINEAR)
    bb,bg,br = cv2.split(bg)
    chroma = (LOG[r] - LOG[b]) - (LOG[br] - LOG[bb])
    dark = bg.astype(np.int16) - g
    return chroma, dark


def locate(side):
    if side.ndim != 3 or side.shape[2] != 3 or side.shape[0]*8 != side.shape[1]*9 or side.dtype != np.uint8:
        raise ValueError("Expected an unrotated uint8 BGR half-field in 8:9 aspect ratio")
    scaled = cv2.resize(side, (480,540), interpolation=cv2.INTER_AREA)
    if has_handling_object(scaled):
        return None
    circle = well_circle(scaled[:,:,1])
    if circle is None:
        return None
    cx,cy,radius = circle
    chroma, dark = fields(scaled)
    core = (chroma > .14) & (dark >= 12)
    weak = np.uint8((chroma > .065) & (dark >= 5))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    hits = []
    for j in np.flatnonzero((stats[1:,4] >= 8) & (stats[1:,4] <= 4600)) + 1:
        x,y,w,h,area=stats[j]
        sl = np.s_[y:y+h,x:x+w]
        mask = labels[sl] == j
        strong = core[sl] & mask
        n = np.count_nonzero(strong)
        if n < 7 or n < .08*area or max(w,h) > 175:
            continue
        # Suppress weak wall-rim extensions beyond the coloured body neighbourhood.
        close = cv2.dilate(strong.astype(np.uint8), KERNEL).astype(bool) & mask
        yy,xx = np.nonzero(close)
        if np.hypot(xx.mean()+x-cx, yy.mean()+y-cy) > radius+8:
            continue
        score = n * np.median(chroma[sl][strong]) * np.sqrt(np.median(dark[sl][strong]))
        hits.append((score, (float((xx.mean()+x+.5)*8),float((yy.mean()+y+.5)*8))))
    hits.sort(reverse=True)
    if not hits or (len(hits)>1 and hits[1][0] > .45*hits[0][0]):
        return None
    return hits[0][1]
