import csv,json,math,zlib
from pathlib import Path
import numpy as np
SPEC=json.loads((Path(__file__).with_name("config.json")).read_text())["temporal_qc"]
def stable(a,b):
    if not a or not b:return False
    if abs(int(a['frame'])-int(b['frame']))!=1:return False
    try:
        v1,v2=float(a['area']),float(b['area'])
        width=min(v1/float(a['major']),v2/float(b['major']))
        displacement=math.hypot(float(a['x'])-float(b['x']),float(a['y'])-float(b['y']))
        return all(math.isfinite(x) for x in [v1,v2,width,displacement]) and min(v1,v2)>=SPEC['min_area_ratio']*max(v1,v2) and displacement<=SPEC['width_multiple']*width
    except (ValueError,TypeError,ZeroDivisionError):return False

def apply(rows,flag='quality_flag'):
    for i,r in enumerate(rows):
        if i and int(r['frame'])<=int(rows[i-1]['frame']):raise ValueError('non-increasing frame index')
        old=r.get('raw_flag',r[flag]);r['raw_flag']=old;r['raw_reason']=r.get('raw_reason',r['reason'])
        r[flag]=old;r['reason']=r['raw_reason']
        if old=='ok' and sum(stable(r,rows[i+offset]) for offset in SPEC['neighbors'] if 0<=i+offset<len(rows))<SPEC['minimum_stable_neighbors']:
            r[flag]='uncertain';r['reason']='adjacent_discontinuity'
    return rows
def fraction(ring,x,y,mask):
    ox,oy,band=ring;x-=ox;y-=oy;h,w=mask.shape
    a,b=max(0,x),max(0,y);c,d=min(x+w,band.shape[1]),min(y+h,band.shape[0])
    if c<=a or d<=b:return 0.
    fg=np.count_nonzero(mask)
    return np.count_nonzero(band[b:d,a:c]&mask[b-y:d-y,a-x:c-x].astype(bool))/fg if fg else 0.
