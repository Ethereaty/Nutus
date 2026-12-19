import math
import numpy as np
import cv2
def geometry(mask):
    vertical, horizontal = np.nonzero(mask)
    if len(horizontal) < 9:
        return None
    points = np.column_stack((horizontal, vertical)).astype(float)
    center = points.mean(axis=0)
    centered = points - center
    values, vectors = np.linalg.eigh((centered.T @ centered) / (len(points)-1))
    if values[-1] <= 0 or values[0] <= 0:
        return None
    length, width = 4*np.sqrt(values[::-1])
    axis = vectors[:, -1]
    projection = centered[:,0]*axis[0] + centered[:,1]*axis[1]
    start, stop = float(projection.min()), float(projection.max())
    bend = None
    if length/width > 1.10:
        groups = np.searchsorted([start+(stop-start)/3, start+2*(stop-start)/3], projection, side='right')
        counts = np.bincount(groups, minlength=3)
        if min(counts) >= 3:
            centers = np.column_stack([np.bincount(groups, weights=points[:, col], minlength=3)/counts for col in range(2)])
            first, second = np.diff(centers, axis=0)
            if np.linalg.norm(first) and np.linalg.norm(second):
                bend = math.degrees(math.atan2(abs(first[0]*second[1]-first[1]*second[0]), first@second))
    return length, width/length, bend, center, axis, start, stop
