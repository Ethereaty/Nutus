"""Extract frozen continuous features without reading annotation exports."""
import argparse
import csv
import json
import sys
from functools import lru_cache
from math import hypot, isfinite, log
from pathlib import Path
from statistics import median

import numpy as np

DT = 1001/30000
def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

@lru_cache(maxsize=1)
def image_tools():
    import av
    import cv2
    from skimage.metrics import structural_similarity
    from skimage.morphology import convex_hull_image
    from bend import geometry, angles, unpack
    from core import geometry as inertia
    return av, cv2, structural_similarity, convex_hull_image, geometry, angles, unpack, inertia


def registered(previous, current, a, b, src, dst):
    _, cv2, ssim, *_ = image_tools()
    # C12's shape_transform, with inertia measured on the mask's local box.
    if max(src[1], dst[1]) >= 1/1.10:
        return None, None
    u, v = src[4], dst[4]
    if u @ v < 0:
        v = -v
    c, s = u @ v, u[0]*v[1] - u[1]*v[0]
    rotation = np.array([[c,-s],[s,c]])
    transform = np.column_stack((rotation, dst[3] - rotation @ src[3]))

    def warp(image, mode):
        return cv2.warpAffine(image, transform, b.shape[::-1], flags=mode)

    aligned = warp(a, cv2.INTER_NEAREST)
    region = (aligned | b).astype(bool)
    support = warp(np.ones(a.shape, np.float32), cv2.INTER_LINEAR)
    if not np.all(support[region] > .999) or not .8*a.sum() <= aligned.sum() <= 1.2*a.sum():
        return None, None
    iou_loss = 1 - np.count_nonzero(aligned & b)/np.count_nonzero(region)
    _, sim = ssim(warp(previous, cv2.INTER_LINEAR), current, data_range=255,
                  gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True)
    return iou_loss, float(np.percentile(1-sim[region], 95))


def positive_tracks(row,box):
    return row['quality_flag']=='ok' and int(box['nbytes'] or 0)>0 and all(
        float(row[k] or 0)>0 for k in ('area','major','minor'))


def wall(row,box,ellipse):
    if not positive_tracks(row,box) or not all(row[k] for k in ('wall_contact','wall_ellipse_fraction')):
        return '不可用'
    optical,elliptic = (float(row[k])>0 for k in ('wall_contact','wall_ellipse_fraction'))
    if optical and elliptic:
        return '贴壁'
    cx,cy,rx,ry = ellipse
    x,y,w,h = (int(box[k]) for k in ('x0','y0','w','h'))
    radius = hypot(max(abs(x-cx),abs(x+w-cx))/rx,max(abs(y-cy),abs(y+h-cy))/ry)
    if not optical and not elliptic and (1-radius)*min(rx,ry)>20:
        return '离壁'
    return '不确定'


def body(track):
    return float(track['area']),float(track['minor'])/float(track['major'])


@lru_cache(maxsize=8)
def read_native(root,clip,side):
    import json
    from public_io import arena_index, geometry_file, read_tracking
    folder = root/clip
    tracked, meta = read_tracking(folder)
    i = arena_index(side, meta.get('arena_ids', ['L','R']))
    stem = tracked/f'side_{i}'
    frames,boxes = (read_csv(Path(f'{stem}_{suffix}.csv')) for suffix in ('frames','masks'))
    ellipse = json.loads(geometry_file(folder, clip).read_text(encoding='utf-8'))[i]
    if len(frames)!=len(boxes) or any(
            int(t['frame'])!=j or int(b['frame'])!=j or (meta.get('reference_clock', tracked.name == 'c14') and int(t['pts'])!=1001*j)
            for j,(t,b) in enumerate(zip(frames,boxes))):
        raise ValueError(f'nonmatching native frame indices: {clip} {side}')
    if meta.get("parsed_geometry") is not None and ellipse != meta["parsed_geometry"][i]:
        raise ValueError("Saved geometry differs from tracking metadata.")
    if meta.get("quick_mode"):
        raise ValueError("Quick tracking cannot provide full-rate window or baseline samples.")
    times = [float(t["time_s"]) for t in frames]
    if not times or not all(map(isfinite,times)) or any(a >= b for a,b in zip(times,times[1:])):
        raise ValueError("Tracking times must be finite and strictly increasing.")
    if meta.get("time_base"):
        from fractions import Fraction
        unit = float(Fraction(meta["time_base"]))
        first = int(frames[0]["pts"])
        if unit <= 0 or any(abs((int(r["pts"])-first)*unit-t)>1e-5 for t,r in zip(times,frames)):
            raise ValueError("Frame times disagree with recorded PTS.")
    return frames,boxes,ellipse,Path(f'{stem}_masks.bin')


def baseline_indices(frames, reference_clock=True):
    if reference_clock:
        return [round(t/(5*DT)) for t in range(300,1201)]
    from bisect import bisect_left
    times = [float(frame["time_s"]) for frame in frames]
    nearest = set()
    for slot in range(300,1201):
        target = slot/5
        if target > times[-1]:
            break
        right = bisect_left(times,target)
        left = max(0,right-1)
        nearest.add(right if times[right]-target < target-times[left] else left)
    return sorted(nearest)


def outside_baseline_buffer(row, frames, j):
    if row.get('_reference_clock', True) and row["last_frame"]-row["first_frame"] == 88:
        return abs(j-int(row['frame']))*DT > 44*DT+5
    center = float(frames[row['frame']]['time_s'])
    first = float(frames[row['first_frame']]['time_s'])
    last = float(frames[row['last_frame']]['time_s'])
    return abs(float(frames[j]['time_s'])-center) > max(center-first,last-center)+5


def reference(row,where,clocks,data):
    base = clocks.get((row['group'],row['side']))
    if base is None:
        return 0,None,None
    available = base['status']=='visible_release' or (
        base['status']=='unknown' and base['high_or_later_frame']=='0')
    if not available or where not in ('贴壁','离壁'):
        return 0,None,None
    frames,boxes,ellipse,_ = read_native(data,base['clip'],row['side'])
    start = int(base['high_or_later_frame'])
    # 5 Hz from the clip clock, nearest native frame; exclude the short window and buffer.
    indices = baseline_indices(frames, base.get("_reference_clock", True))
    points = [body(frames[j]) for j in indices if start<=j<len(frames)
              and (row['clip']!=base['clip'] or outside_baseline_buffer(row,frames,j))
              and wall(frames[j],boxes[j],ellipse)==where]
    if len(points)<50:
        return len(points),None,None
    areas,ratios = zip(*points)
    return len(points),median(areas),median(ratios)


def registered_steps(source,intervals,masks,boxes,shapes, row=None):
    av, cv2, *_ = image_tools()
    ids = sorted({i for pair in intervals for i in pair})
    if not ids:
        return []
    needed = set(ids)
    left = max(0,min(int(boxes[i]['x0']) for i in ids)-128)
    top = max(0,min(int(boxes[i]['y0']) for i in ids)-128)
    right = max(int(boxes[i]['x0'])+int(boxes[i]['w']) for i in ids)+128
    bottom = max(int(boxes[i]['y0'])+int(boxes[i]['h']) for i in ids)+128
    gray,packed = {},{}
    from media import selected_frames, to_bgr, gray_pixels
    # Reuse the same decoded frames without confusing BGR-derived gray
    # (registration) with native gray (frame differences).
    reuse = (row or {}).get("_gray_crops")
    if reuse is not None and (right-left)*(bottom-top)*len(ids) > 96*1024**2:
        reuse = None
    for i, frame in selected_frames(source, ids, legacy=(row or {}).get('_reference_clock',True),
                                    sequence_fps=(row or {}).get('_sequence_fps')):
        image = to_bgr(frame)[top:bottom,left:right]
        gray[i] = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if reuse is not None:
            reuse[i] = (left, top, gray_pixels(frame)[top:bottom,left:right].copy())
        x,y = int(boxes[i]['x0'])-left,int(boxes[i]['y0'])-top
        m = masks[i]
        packed[i] = np.zeros(gray[i].shape,np.uint8)
        packed[i][y:y+m.shape[0],x:x+m.shape[1]] = m
    if set(gray)!=needed:
        raise ValueError(f'missing source PTS: {source.name}')
    placed = {}
    for i in ids:
        shape = list(shapes[i])
        shape[3] = shape[3] + [int(boxes[i]['x0'])-left, int(boxes[i]['y0'])-top]
        placed[i] = shape
    return [registered(gray[a],gray[b],packed[a],packed[b],placed[a],placed[b])
            for a,b in intervals]


def sampled_frames(lo, hi):
    if hi-lo != 88:
        raise ValueError('expected 89 native frames')
    return [lo+round(i*(hi-lo)/14) for i in range(15)]


def window_samples(row):
    if "_sample_indices" in row:
        return row["_sample_indices"]
    return sampled_frames(int(row["first_frame"]), int(row["last_frame"]))


def elapsed(row, frames, a, b):
    if row.get("_reference_clock", True):
        return (b-a)*DT
    return float(frames[b]["time_s"])-float(frames[a]["time_s"])


def summarize(result, name, values, reducer=median):
    valid = [v for v in values if v is not None]
    result[name+'_n'] = len(valid)
    result[name] = reducer(valid) if len(valid)>=5 else None


def conditions(result, prefix, checks):
    summarize(result,prefix+'_fraction',checks,lambda v: sum(v)/len(v))
    result[prefix+'_consecutive_n'] = result[prefix+'_fraction_n']
    result[prefix+'_consecutive'] = (
        int(any(a and b for a,b in zip(checks,checks[1:])))
        if result[prefix+'_fraction'] is not None else None)


def initial_median(values):
    first = values[:3]
    return median(first) if len(first)==3 and None not in first else None


def length_drop(result, name, values, baseline):
    summarize(result,name,values if baseline else (),
              lambda valid: max(0., (baseline-min(valid))/baseline))


def adjacent_deltas(values):
    return [None if a is None or b is None else b-a for a,b in zip(values,values[1:])]


def reversal_count(result, name, deltas):
    checks = [None if a is None or b is None else a*b<0
              for a,b in zip(deltas,deltas[1:])]
    summarize(result,name,checks,sum)


def summarize_events(result, lengths, ratios, arcs, ssim_steps, bend_steps):
    l0,r0 = initial_median(lengths),initial_median(ratios)
    length_drop(result,'length_drop_max',lengths,l0)
    length_drop(result,'arc_drop_max',arcs,initial_median(arcs))
    sync = [None if None in (l0,r0,length,ratio) else length<l0 and ratio>r0
            for length,ratio in zip(lengths,ratios)]
    summarize(result,'ratio_rise_sync_points',sync,sum)

    valid = [v for v in ssim_steps if v is not None]
    threshold = 2*median(valid) if valid else None
    high = [None if v is None else v>threshold for v in ssim_steps]
    peaks = [None if b is None else b and not a for a,b in zip([None,*high],high)]
    summarize(result,'ssim_peak_count',peaks,sum)
    reversal_count(result,'ssim_reversal_count',adjacent_deltas(ssim_steps))
    reversal_count(result,'bend_reversal_count',bend_steps)


def measure(row, clocks, data, movies, scale, lock):
    _, _, _, hull, geometry, angles, unpack, inertia = image_tools()
    frames,boxes,ellipse,blob = read_native(data,row['clip'],row['side'])
    lo,n,hi = (int(row[k]) for k in ('first_frame','frame','last_frame'))
    if not 0 <= lo < n < hi < len(frames):
        raise ValueError('window outside native frames or mismatched center')
    ids = window_samples(row)
    good = {j for j in range(lo,hi+1) if positive_tracks(frames[j],boxes[j])}
    places = {j:wall(frames[j],boxes[j],ellipse) for j in ids}
    baseline = {w:reference(row,w,clocks,data) for w in ('贴壁','离壁')}
    result = dict(J1=row['J1'], sample_points=len(ids), sample_steps=len(ids)-1,
                  baseline_wall_n=baseline['贴壁'][0], baseline_off_wall_n=baseline['离壁'][0])
    points, masks, shapes = {}, {}, {}
    with blob.open('rb') as f:
        for j in ids:
            if j not in good:
                continue
            m = unpack(boxes[j],f)
            area = int(m.sum())
            if area != int(frames[j]['area']):
                raise ValueError('mask area mismatch')
            _,a0,r0 = baseline.get(places[j],(0,None,None))
            shape = inertia(m)
            length, r = (float(frames[j][k]) for k in ('major','minor'))
            r /= length
            geom,_ = geometry(m)
            bend = (None,None,None)
            arc = None
            if geom is not None:
                arc = float(np.linalg.norm(np.diff(geom['path'],axis=0),axis=1).sum())
                try:
                    bend = tuple(map(float,angles(geom['path'])))
                except ValueError:
                    pass
            points[j] = dict(A=area,R=r,L=length,S=area/int(hull(m).sum()),
                             B=bend[0],T=bend[1],Q=bend[2],arc=arc if arc else None,
                             a=area/a0 if a0 else None,r=r/r0 if r0 else None)
            if shape is not None:
                masks[j], shapes[j] = m, shape
    for key in ('A','R','L','S','B','T','Q','a','r'):
        summarize(result,key+'_median',[points[j][key] for j in points])
    for threshold in lock['grid']['curl']['thresholds']:
        checks = [None if (p:=points.get(j,{})).get('B') is None else
                  p['B']>=threshold and p['T']>0 and p['B']/p['T']>=lock['grid']['curl']['turn_share']
                  for j in ids]
        conditions(result,f'curl_{threshold}',checks)
    for threshold in lock['grid']['sideStand']['thresholds']:
        checks = [None if (p:=points.get(j,{})).get('a') is None else
                  p['a']<=threshold and p['r']<=lock['grid']['sideStand']['ratio_max']
                  for j in ids]
        conditions(result,f'side_{threshold:.2f}',checks)
    pairs = list(zip(ids,ids[1:]))
    spans = [(x,y) for x,y in pairs if all(j in good for j in range(x,y+1))]
    for key,name,fn in [('A','area_log_speed_median',log),('R','ratio_speed_median',float),
                        ('L','length_log_speed_median',log)]:
        summarize(result,name,[abs(fn(points[y][key])-fn(points[x][key]))/elapsed(row,frames,x,y)
                               for x,y in spans])
    both = [(x,y) for x,y in spans if x in shapes and y in shapes]
    reg = registered_steps(movies/row['source'],both,masks,boxes,shapes,row)
    for name,i,fn in [('iou_loss_median',0,median),('ssim_p95_median',1,median),('ssim_p95_max',1,max)]:
        summarize(result,name,[v[i] for v in reg],fn)

    registered_by_pair = dict(zip(both,reg))
    continuous_pairs = set(spans)
    bends = [points.get(j,{}).get('B') for j in ids]
    summarize_events(
        result,
        [points.get(j,{}).get('L') for j in ids],
        [points.get(j,{}).get('R') for j in ids],
        [points.get(j,{}).get('arc') for j in ids],
        [registered_by_pair.get(pair,(None,None))[1] for pair in pairs],
        [delta if pair in continuous_pairs else None
         for pair,delta in zip(pairs,adjacent_deltas(bends))],
    )

    def xy(j):
        if frames[j]["quality_flag"] != "ok":
            return None
        vals = tuple(float(frames[j][k] or 'nan') for k in ('x','y'))
        return vals if all(map(isfinite,vals)) else None

    def displacement(x,y):
        a,b = xy(x),xy(y)
        return hypot(a[0]-b[0],a[1]-b[1])*scale if a is not None and b is not None else None

    result['centroid_net_mm'] = displacement(lo,hi)
    result['centroid_net_mm_n'] = sum(xy(j) is not None for j in (lo,hi))
    lengths = [displacement(x,y) for x,y in pairs if all(xy(j) is not None for j in range(x,y+1))]
    result['centroid_path_mm_n'] = len(lengths)
    result['centroid_path_mm'] = sum(lengths) if len(lengths)==len(pairs) else None
    return result
