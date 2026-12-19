"""Score prelisted windows from a frozen full-rate track; timestamps use 1/30000 s."""
import argparse
import csv
import os
import tempfile
from pathlib import Path
import numpy as np
from tracker import path30


def measure(track, plan, scale):
    by_side={'left':[], 'right':[]}
    with track.open(newline='',encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            seq=by_side[r['side']]
            k=len(seq)
            if int(r['frame'])!=k or int(r['pts'])!=1001*k or r['break_before'] not in ('0','1'):
                raise ValueError('Unexpected native frame, PTS, or discontinuity flag')
            seq.append((float(r['x'] or 'nan'),float(r['y'] or 'nan'), r['break_before']=='1'))
    if not by_side['left'] or len(by_side['left'])!=len(by_side['right']):
        raise ValueError('Input must include the complete two-sided recording')
    arrays={s:np.array(rows) for s,rows in by_side.items()}
    with plan.open(newline='',encoding='utf-8-sig') as stream:
        windows=list(csv.DictReader(stream))
    if not windows or len({r['id'] for r in windows})!=len(windows):
        raise ValueError('Window IDs must be present and unique')
    out=[]
    for r in windows:
        side=r['side'];start=int(r['start_pts_30000'])
        if start<0 or not r['id'] or side not in arrays:
            raise ValueError('Invalid window metadata')
        q=arrays[side]
        path=path30(q[:,:2],q[:,2],start/30000,scale)
        out.append(dict(id=r['id'],side=side,start_pts_30000=start,complete=int(path is not None),path_mm=path))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('track','plan','output'):
        p.add_argument(field,type=Path)
    p.add_argument('--px-per-mm',required=True,type=float)
    a=p.parse_args()
    rows=measure(a.track,a.plan,a.px_per_mm)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=a.output.parent) as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name,a.output)
