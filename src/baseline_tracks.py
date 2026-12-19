import numpy as np
from extract_c20 import ef, geometry, summarize, KEYS
GEOMETRIC=KEYS[4:18]
def relative_tracks(row, clocks, root):
    base=clocks.get((row['group'],row['side']))
    frames,boxes,ellipse,_=ef.read_native(root,row['clip'],row['side'])
    ids=ef.window_samples(row)
    places=[ef.wall(frames[j],boxes[j],ellipse) for j in ids]
    good={j for j in range(ids[0],ids[-1]+1) if ef.positive_tracks(frames[j],boxes[j])}
    continuous=[all(j in good for j in range(a,b+1)) for a,b in zip(ids,ids[1:])]
    def values(track):
        return dict(A=float(track['area']),L=float(track['major']),W=float(track['minor']),R=float(track['minor'])/float(track['major']))
    refs={}
    answer={'J1':row['J1']}
    for wall in ('贴壁','离壁'):
        points=[]
        if base and (base['status']=='visible_release' or (base['status']=='unknown' and base['high_or_later_frame']=='0')):
            baseline_frames,baseline_boxes,baseline_ellipse,_=ef.read_native(root,base['clip'],row['side'])
            for j in ef.baseline_indices(baseline_frames,base.get("_reference_clock",True)):
                if int(base['high_or_later_frame'])<=j<len(baseline_frames) and (row['clip']!=base['clip'] or ef.outside_baseline_buffer(row,baseline_frames,j)) and ef.wall(baseline_frames[j],baseline_boxes[j],baseline_ellipse)==wall:
                    points.append(values(baseline_frames[j]))
        for key in ('A','L','W','R'):
            answer[f'baseline_{wall}_{key}_n']=len(points)
            refs[(wall,key)]=float(np.median([p[key] for p in points])) if len(points)>=50 else None
    for key in ('A','L','W','R'):
        series=[]
        for j,wall in zip(ids,places):
            ref=refs.get((wall,key))
            series.append(values(frames[j])[key]/ref if j in good and ref and ref>0 else None)
        summarize(answer,'relative_'+key,series,ids,continuous,
                  times=None if row.get("_reference_clock",True) else [float(frames[j]["time_s"]) for j in ids])
    return answer
