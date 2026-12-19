import zlib
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from motion_geometry import mask_geometry
def angles(path):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    # Interior 5–95%, ten equal-length chords. Both directions of tracing give identical scores.
    points = np.stack([np.interp(np.linspace(.05,.95,11)*arc[-1],arc,coord) for coord in path.T],axis=1)
    vec = np.diff(points,axis=0)
    if np.min(np.linalg.norm(vec,axis=1)) < 1e-6:
        raise ValueError('collapsed chord')
    turns = np.degrees(np.diff(np.unwrap(np.arctan2(vec[:,1],vec[:,0]))))
    return abs(turns.sum()), np.abs(turns).sum(), np.linalg.norm(path[0]-path[-1])/arc[-1]

from contextlib import contextmanager
from contextvars import ContextVar

_window_cache = ContextVar("window_geometry", default=None)


@contextmanager
def window_geometry_cache():
    """Reuse identical masks across feature extractors within one window."""
    token = _window_cache.set({})
    try:
        yield
    finally:
        _window_cache.reset(token)


def geometry(mask):
    cache = _window_cache.get()
    if cache is None or mask.nbytes > 2**21:
        return _geometry(mask)
    key = (mask.shape, mask.dtype.str, mask.tobytes())
    if key not in cache:
        if len(cache) >= 15:
            return _geometry(mask)
        cache[key] = _geometry(mask)
    return cache[key]


def _geometry(mask):
    if cv2.connectedComponents(mask)[0] != 2:
        return None,'多连通域'
    if np.any(binary_fill_holes(mask) != mask):
        return None,'轮廓有孔'
    body = mask_geometry(mask)
    if body is None:
        return None,'无可用主骨架'
    xy = np.rint(body['path']).astype(int)
    if not mask[xy[:,1],xy[:,0]].all():
        return None,'中线越出掩膜'
    return body,'可算'

def unpack(row,file):
    w,h = int(row['w']),int(row['h'])
    file.seek(int(row['offset']))
    try:
        data = zlib.decompress(file.read(int(row['nbytes'])))
    except zlib.error as exc:
        raise ValueError("Corrupted compressed mask.") from exc
    if min(w,h) <= 0 or len(data) != (w*h+7)//8:
        raise ValueError("Mask dimensions disagree with stored bytes.")
    bits = np.unpackbits(np.frombuffer(data,np.uint8))
    return bits[:w*h].reshape(h,w)
