from pathlib import Path
import numpy as np
def features(row,root):
    import legacy_extractor as ef
    from bend import unpack
    from arc_geometry import measure
    clip=row['clip']; lo,hi=int(row['first_frame']),int(row['last_frame'])
    if not clip or clip in ('.','..') or Path(clip).name!=clip or lo<0: raise ValueError('invalid window')
    frames,boxes,_,blob=ef.read_native(root,clip,row['side']); mid=[]; side=[]
    with blob.open('rb') as handle:
        for frame in ef.window_samples(row):
            track,box=frames[frame],boxes[frame]
            if not ef.positive_tracks(track,box):continue
            mask=unpack(box,handle)
            if mask.sum()!=int(track['area']): raise ValueError(f"Mask area mismatch at frame {frame}")
            bend,_,result=measure(mask,float(track['minor'])/float(track['major']))
            if np.isfinite(bend):mid.append(bend)
            elif result is not None:side.append(result[0]*result[1])
    return dict(B=max(mid) if len(mid)>=5 else None,missing_evidence=max(side) if len(side)>=5 else None)
