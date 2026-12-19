from collections import defaultdict
import hashlib
import av, cv2, numpy as np
import legacy_extractor as ef
from arc_geometry import measure as arc_measure
from bend import angles
def frame_pairs(m, root, video):
 lo=int(m['first_frame']);hi=int(m.get('last_frame',lo+88));ids=ef.window_samples(dict(m,last_frame=hi));r=max(1,round(.10/float(m['mm_per_px'])))
 native,boxes,_,blob=ef.read_native(root,m['clip'],m['side'])
 valid={j for j in range(lo,hi+1) if ef.positive_tracks(native[j],boxes[j])}
 pairs=[(a,b) for a,b in zip(ids,ids[1:]) if all(j in valid for j in range(a,b+1))]
 indices=sorted({j for ab in pairs for j in ab});ans=dict(J1=m['J1'],radius_px=r,steps=len(pairs),score=None,background=None)
 if len(pairs)<5:return ans, None
 x=min(int(boxes[j]['x0']) for j in indices);y=min(int(boxes[j]['y0']) for j in indices)
 x1=max(int(boxes[j]['x0'])+int(boxes[j]['w']) for j in indices);y1=max(int(boxes[j]['y0'])+int(boxes[j]['h']) for j in indices)
 x=max(0,x-r-12);y=max(0,y-r-12);
 from media import VideoSource, selected_frames, gray_pixels
 source=VideoSource(video,m.get('_sequence_fps'));width,height=source.width,source.height
 x1=min(width,x1+r+12);y1=min(height,y1+r+12)
 masks={};frames={}
 with blob.open('rb') as handle:
  for j in indices:
   box=boxes[j];mask=ef.image_tools()[6](box,handle)
   if int(mask.sum())!=int(native[j]['area']): raise ValueError(f"Mask area mismatch at frame {j}")
   lx=int(box['x0'])-x;ly=int(box['y0'])-y
   canv=np.zeros((y1-y,x1-x),np.uint8);canv[ly:ly+mask.shape[0],lx:lx+mask.shape[1]]=mask;masks[j]=canv
 for j in indices:
  cached = m.get("_gray_crops", {}).get(j)
  if cached is not None:
   left,top,crop=cached
   if left<=x and top<=y and x1<=left+crop.shape[1] and y1<=top+crop.shape[0]:
    frames[j]=crop[y-top:y1-top,x-left:x1-left].astype(np.int16)
 remaining=set(indices)-frames.keys()
 for j,f in selected_frames(video, remaining, legacy=m.get('_reference_clock',True),
                           sequence_fps=m.get('_sequence_fps')):
  frames[j]=gray_pixels(f)[y:y1,x:x1].astype(np.int16)
 frames={j:frames[j] for j in indices if j in frames}
 if frames.keys()!=masks.keys(): raise ValueError("Frame and mask indices differ.")
 kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1));vals=[];bg=[]
 for a,b in pairs:
  roi=cv2.dilate(masks[a]|masks[b],kernel).astype(bool)
  diff=np.abs(frames[b]-frames[a]);area=(int(masks[a].sum())+int(masks[b].sum()))/2
  vals.append(float(diff[roi].sum()/area))
  if (~roi).any():bg.append(float(diff[~roi].mean()))
 ans.update(score=float(np.median(vals)),background=float(np.median(bg)) if bg else None)
 return ans, dict(pairs=pairs, indices=indices, native=native, valid=valid, masks=masks, frames=frames, x=x, y=y, kernel=kernel, boxes=boxes, vals=vals, ids=ids)
def quant(data,level): return float(np.quantile(data,level)) if len(data) else np.nan

def extract(row, root, video):
    official, cache=frame_pairs(row, root, video)
    if cache is None:
        return dict(J1=row["J1"], steps=official["steps"], B=None)
    scale=float(row['mm_per_px'])
    key=row['J1']; pairs=cache['pairs']; ids=cache['indices']; scale=float(row['mm_per_px']); track=cache['native']; good=cache['valid']
    out=dict(J1=key,frames=';'.join(map(str,ids)),pairs=';'.join(f'{left}:{right}' for left,right in pairs),B=official['score'],steps=len(pairs),net_locked=row.get('net_mm'))
    if len(pairs)<5:return out
    masks=cache['masks']; frames=cache['frames']; origin=np.array([cache['x'],cache['y']]); kernel=cache['kernel']; nums=defaultdict(list); ends={}; length={}; curvature=[]; audit=[]
    cent={idx:np.array([float(track[idx][col]) for col in ('x','y')]) for idx in ids}
    deltas={pair:(cent[pair[1]]-cent[pair[0]])*scale for pair in pairs}
    for (left,mid),step in deltas.items():
        nums['speed'].append(np.linalg.norm(step)/ef.elapsed(row,track,left,mid)); nums['dist'].append(np.linalg.norm(step))
        for (start,right),nextstep in deltas.items():
            if mid==start and min(np.linalg.norm(step),np.linalg.norm(nextstep))>1e-8:
                angle=abs(np.arctan2(step[0]*nextstep[1]-step[1]*nextstep[0],step@nextstep)); nums['turn'].append(angle/(.5*(np.linalg.norm(step)+np.linalg.norm(nextstep))))
    q_values=[]; bends=[]; sides=[]; missing=[]
    for idx in ids:
        box=cache['boxes'][idx]; xy=np.array([int(box['x0']),int(box['y0'])]); lx,ly=xy-origin; mask=masks[idx][ly:ly+int(box['h']),lx:lx+int(box['w'])]; body,_=ef.image_tools()[4](mask)
        ratio=float(track[idx]['minor'])/float(track[idx]['major'])
        bend,_,side=arc_measure(mask,ratio)
        if np.isfinite(bend): bends.append(bend)
        if side is not None:
            sides.append(side[0])
            if not np.isfinite(bend): missing.append(side[0]*side[1])
        if body is not None:
            try: q_values.append(angles(body['path'])[2])
            except ValueError: pass
        if body is None:continue
        path=body['path']; arc=np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]; res=np.stack([np.interp(np.linspace(.05,.95,11)*arc[-1],arc,col) for col in path.T],axis=1); vec=np.diff(res,axis=0)
        if np.min(np.linalg.norm(vec,axis=1))<1e-6:continue
        curvature.extend(abs(np.diff(np.unwrap(np.arctan2(vec[:,1],vec[:,0]))))/.09); ends[idx]=path[[0,-1]]+xy-cent[idx]; length[idx]=arc[-1]
    for (left,right),original in zip(pairs,cache['vals']):
        ma,mb=masks[left],masks[right]; union=ma|mb; roi=cv2.dilate(union,kernel).astype(bool); yy,xx=np.nonzero(roi); pts=np.column_stack((xx,yy)); both=np.column_stack(np.nonzero(union)[::-1]); center=(cent[left]+cent[right])/2-origin
        axis=np.linalg.eigh(np.cov(both.T))[1][:,-1]; projected=both@axis; cuts=np.quantile([projected.min(),projected.max()],[1/3,2/3]); regions=np.searchsorted(cuts,pts@axis); diff=np.abs(frames[right]-frames[left])[roi]; area=(ma[roi].astype(float)+mb[roi])/2
        totals=np.bincount(regions,weights=diff,minlength=3); areas=np.bincount(regions,weights=area,minlength=3)
        if not np.all(areas>0):
            raise ValueError(f"Regional frame difference unavailable for frames {left} and {right}: a region has no measured contour pixels. Inspect the masks or choose a different window.")
        if not np.isclose(totals.sum()/areas.sum(),original):
            raise ValueError(f"Regional frame difference failed consistency at frames {left} and {right}. Inspect the source and saved masks.")
        regional=totals/areas; nums['end_hi'].append(max(regional[0],regional[2]));nums['end_lo'].append(min(regional[0],regional[2]));nums['middle'].append(regional[1]); change=pts[diff>=8]; nums['fraction'].append(len(change)/len(pts)); unit=np.sqrt(areas.sum())
        if len(change):
            ctr=change.mean(axis=0);nums['offset'].append(np.linalg.norm(ctr-center)/unit);nums['spread'].append(np.sqrt(((change-ctr)**2).sum(axis=1).mean())/unit)
        if left in ends and right in ends:
            match=min((np.linalg.norm(ends[left]-candidate,axis=1) for candidate in [ends[right],ends[right][::-1]]),key=np.sum);nums['end_shift'].append(max(match)/np.mean([length[left],length[right]]))
        pass
    planned=cache['ids']; isolated=sorted(set(planned)&good-set(ids));out.update(isolated_valid=';'.join(map(str,isolated)),planned=';'.join(map(str,planned)),axis_n=len(ends),axis_missing=1-len(ends)/len(ids),net=np.linalg.norm(cent[ids[-1]]-cent[ids[0]])*scale,path=sum(nums['dist']),speed50=quant(nums['speed'],.5),speed90=quant(nums['speed'],.9),turn90=quant(nums['turn'],.9),curv50=quant(curvature,.5),curv90=quant(curvature,.9),length_ratio=min(length.values())/max(length.values()) if len(length)>=5 else np.nan,end_shift=quant(nums['end_shift'],.9) if len(nums['end_shift'])>=5 else np.nan)
    for col in ('end_hi','end_lo','middle','offset','spread','fraction'):
        out[col]=quant(nums[col],.5)
    out['fraction90']=quant(nums['fraction'],.9);out['gray_sha256']=hashlib.sha256(b''.join(frames[idx].astype(np.uint8).tobytes() for idx in ids)).hexdigest();out['roi_xywh']=','.join(map(str,[*origin,frames[ids[0]].shape[1],frames[ids[0]].shape[0]]))
    out['B']=official['score']
    out['angle']=max(sides) if len(sides)>=5 else None
    available=[max(values) for values in (bends,missing) if len(values)>=5]
    out['bend_evidence']=max(available) if available else None
    out['new_Q_min']=min(q_values) if len(q_values)>=5 else None
    out['silhouette_axis_peak']=max(bends) if len(bends)>=5 else None
    out['silhouette_edge_peak']=max(missing) if len(missing)>=5 else None
    return out
