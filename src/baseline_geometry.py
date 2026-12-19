import numpy as np
from extract_c20 import ef, geometry, summarize, KEYS
GEOMETRIC=KEYS[4:18]
def reference_points(base,root):
    if not base or not (base['status']=='visible_release' or (base['status']=='unknown' and base['high_or_later_frame']=='0')):return []
    frames,boxes,ellipse,blob=ef.read_native(root,base['clip'],base['side'])
    places={j:ef.wall(frames[j],boxes[j],ellipse) for j in ef.baseline_indices(frames,base.get("_reference_clock",True)) if int(base['high_or_later_frame'])<=j<len(frames)}
    eligible={wall for wall in ('贴壁','离壁') if list(places.values()).count(wall)>=50}
    unpack=ef.image_tools()[6]
    points=[]
    with blob.open('rb') as handle:
        for j,wall in places.items():
            if wall in eligible:
                data=geometry(unpack(boxes[j],handle),frames[j]);points.append((j,wall,{key:data[key] for key in GEOMETRIC}))
    return points

def relative_geometry(row,base,refs,root):
    frames,boxes,ellipse,blob=ef.read_native(root,row['clip'],row['side'])
    ids=ef.window_samples(row)
    places={j:ef.wall(frames[j],boxes[j],ellipse) for j in ids}
    good={j for j in range(ids[0],ids[-1]+1) if ef.positive_tracks(frames[j],boxes[j])}
    continuous=[all(j in good for j in range(a,b+1)) for a,b in zip(ids,ids[1:])]
    unpack=ef.image_tools()[6];points={}
    with blob.open('rb') as handle:
        for j in ids:
            if j in good:points[j]=geometry(unpack(boxes[j],handle),frames[j])
    filtered=[(j,wall,data) for j,wall,data in refs if row['clip']!=base['clip'] or ef.outside_baseline_buffer(row,frames,j)] if base else []
    out={'J1':row['J1']};reference={}
    for wall in ('贴壁','离壁'):
        for key in GEOMETRIC:
            valid=[p[key] for _,w,p in filtered if w==wall and p[key] is not None]
            out[f'baseline_{wall}_{key}_n']=len(valid)
            reference[(wall,key)]=float(np.median(valid)) if len(valid)>=50 else None
    for key in GEOMETRIC:
        values=[]
        for j in ids:
            v=points.get(j,{}).get(key);ref=reference.get((places[j],key))
            values.append(v/ref if v is not None and ref is not None and ref>0 else None)
        summarize(out,'relative_'+key,values,ids,continuous,
                  times=None if row.get("_reference_clock",True) else [float(frames[j]["time_s"]) for j in ids])
    return out
