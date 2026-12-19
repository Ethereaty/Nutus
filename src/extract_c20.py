import numpy as np
from pathlib import Path
import legacy_extractor as ef
KEYS = ('A','L','W','R','S','B','T','Q','arc','defect_depth','defect_count','compactness','skeleton_length','branches','curvature_max','curvature_high','holes','hole_fraction','gray_mean','gray_p10','gray_p50','gray_p90','gray_skew','dark_fraction','red_blue_fraction','gradient_energy')
def geometry(mask, track):
    import cv2
    from scipy.ndimage import binary_fill_holes, convolve, label
    from skimage.morphology import skeletonize
    _, _, _, hull, centerline, angles, _, _ = ef.image_tools()
    area = int(mask.sum())
    major, minor = float(track['major']), float(track['minor'])
    if area != int(track['area']) or area <= 0 or not major > 0:
        raise ValueError("Invalid mask area or major axis.")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    depths = []
    if len(contour) >= 4:
        try:
            ch = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, ch) if len(ch) >= 3 else None
            if defects is not None:
                depths = defects.reshape(-1,4)[:,3] / (256 * major)
        except cv2.error:
            depths = None
    skeleton = skeletonize(mask.astype(bool))
    neighbors = convolve(skeleton.astype(np.uint8), np.ones((3,3),np.uint8), mode='constant') - skeleton
    holes = binary_fill_holes(mask) & ~mask.astype(bool)
    points = np.vstack((contour[:,0,:], contour[0,0,:]))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    curvature = None
    if arc[-1] > 0:
        spaced = np.stack([np.interp(np.arange(64)*arc[-1]/64,arc,coord) for coord in points.T],axis=1)
        first = spaced - np.roll(spaced,2,axis=0)
        second = np.roll(spaced,-2,axis=0) - spaced
        curvature = np.degrees(np.arctan2(np.abs(first[:,0]*second[:,1]-first[:,1]*second[:,0]),np.sum(first*second,axis=1)))
    answer = dict(A=area,L=major,W=minor,R=minor/major,S=area/int(hull(mask).sum()),B=None,T=None,Q=None,arc=None,
                  defect_depth=None if depths is None else float(max(depths,default=0)),
                  defect_count=None if depths is None else int(np.sum(np.asarray(depths)>.02)),compactness=perimeter**2/area,
                  skeleton_length=int(skeleton.sum()),branches=int(label(skeleton & (neighbors>=3),np.ones((3,3)))[1]),
                  curvature_max=None if curvature is None else float(max(curvature)),curvature_high=None if curvature is None else float(np.mean(curvature>45)),
                  holes=int(label(holes)[1]),hole_fraction=float(holes.sum()/area))
    body,_ = centerline(mask)
    if body is not None:
        answer['arc'] = float(np.linalg.norm(np.diff(body['path'],axis=0),axis=1).sum())
        try:
            answer.update(zip(('B','T','Q'),map(float,angles(body['path']))))
        except ValueError:
            pass
    return answer

def appearance(bgr, mask):
    import cv2
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    valid = mask.astype(bool)
    values = gray[valid].astype(float)
    mean, std = values.mean(), values.std()
    inner = cv2.erode(mask,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    return dict(gray_mean=float(mean),gray_p10=float(np.percentile(values,10)),gray_p50=float(np.median(values)),gray_p90=float(np.percentile(values,90)),gray_skew=float(np.mean(((values-mean)/std)**3)) if std>0 else None,dark_fraction=float(np.mean(values<96)),red_blue_fraction=float(np.mean(bgr[:,:,2][valid]>bgr[:,:,0][valid])),gradient_energy=float(np.mean((gx*gx+gy*gy)[inner])) if inner.any() else None)

def summarize(out, key, series, ids, continuous, step=False, times=None):
    values = np.array([np.nan if value is None else value for value in series],float)
    def add(suffix, data, function):
        finite = data[np.isfinite(data)]
        out[f'{key}_{suffix}_n'] = len(finite)
        out[f'{key}_{suffix}'] = float(function(finite)) if len(finite)>=5 else None
    for suffix, function in [('median',np.median),('min',np.min),('max',np.max),('range',np.ptp)]:
        add(suffix,values,function)
    initial = np.median(values[:3])
    if np.isfinite(initial) and initial>0:
        add('drop',(initial-values)/initial,lambda x:max(0,max(x)))
        add('rise',(values-initial)/initial,lambda x:max(0,max(x)))
    else:
        add('drop',np.array([]),np.max)
        add('rise',np.array([]),np.max)
    delta = np.diff(values)/np.diff(ids)/ef.DT if times is None else np.diff(values)/np.diff(times)
    delta[~np.asarray(continuous,bool)] = np.nan
    add('speed_med',np.abs(delta),np.median)
    add('speed_max',np.abs(delta),np.max)
    products = delta[:-1]*delta[1:]
    add('reversals',np.where(np.isfinite(products),products<0,np.nan),np.sum)
    if step:
        threshold = 2*np.nanmedian(values) if np.isfinite(values).any() else np.nan
        high = values>threshold
        add('peaks',np.where(np.isfinite(values),high & ~np.r_[False,high[:-1]],np.nan),np.sum)

def window(row, root, video):
    import av
    import cv2
    cv2.setNumThreads(1)
    path = Path(video)
    frames,boxes,ellipse,blob = ef.read_native(root,row['clip'],row['side'])
    lo,hi = int(row['first_frame']),int(row['last_frame'])
    ids = ef.window_samples(row)
    good = {j for j in range(lo,hi+1) if ef.positive_tracks(frames[j],boxes[j])}
    usable = set(ids)&good
    places = {j:ef.wall(frames[j],boxes[j],ellipse) for j in ids}
    points,masks,shapes,gray,packed = {},{},{},{},{}
    unpack,inertia = ef.image_tools()[6:]
    with blob.open('rb') as handle:
        for j in sorted(usable):
            mask = unpack(boxes[j],handle)
            points[j] = geometry(mask,frames[j])
            masks[j] = mask
            shapes[j] = inertia(mask)
    if usable:
        left = max(0,min(int(boxes[j]['x0']) for j in usable)-128)
        top = max(0,min(int(boxes[j]['y0']) for j in usable)-128)
        right = max(int(boxes[j]['x0'])+int(boxes[j]['w']) for j in usable)+128
        bottom = max(int(boxes[j]['y0'])+int(boxes[j]['h']) for j in usable)+128
        from media import selected_frames, to_bgr
        for j, frame in selected_frames(path, usable, legacy=row.get('_reference_clock',True),
                                        sequence_fps=row.get('_sequence_fps')):
            image=to_bgr(frame)[top:bottom,left:right]
            gray[j]=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            box=boxes[j]
            x,y=int(box['x0'])-left,int(box['y0'])-top
            mask=masks[j]
            h,w=mask.shape
            points[j].update(appearance(image[y:y+h,x:x+w],mask))
            packed[j]=np.zeros(gray[j].shape,np.uint8)
            packed[j][y:y+h,x:x+w]=mask
            if shapes[j] is not None:
                shapes[j]=list(shapes[j]);shapes[j][3]=shapes[j][3]+[x,y]
        if set(gray)!=usable: raise ValueError("Incomplete source frames for postures.")
    out={'J1':row['J1'],'wall_stratum':next(iter(set(places.values()))) if len(set(places.values()))==1 else 'mixed'}
    continuous=[all(j in good for j in range(a,b+1)) for a,b in zip(ids,ids[1:])]
    times = None if row.get('_reference_clock', True) else [float(frames[j]['time_s']) for j in ids]
    for key in KEYS:
        summarize(out,'new_'+key,[points.get(j,{}).get(key) for j in ids],ids,continuous,times=times)
    losses,ssims,diffs=[],[],[]
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))
    for index,(a,b) in enumerate(zip(ids,ids[1:])):
        iou,ssim,diff=None,None,None
        if continuous[index] and a in packed and b in packed:
            if shapes[a] is not None and shapes[b] is not None:
                iou,ssim=ef.registered(gray[a],gray[b],packed[a],packed[b],shapes[a],shapes[b])
            roi=cv2.dilate(packed[a]|packed[b],kernel).astype(bool)
            diff=float(np.abs(gray[a].astype(np.int16)-gray[b].astype(np.int16))[roi].sum()/((packed[a].sum()+packed[b].sum())/2))
        losses.append(iou);ssims.append(ssim);diffs.append(diff)
    for name,series in [('iou',losses),('ssim',ssims),('framediff',diffs)]:
        summarize(out,'new_'+name,series,ids[1:],[True]*(len(ids)-2),step=True,times=None if times is None else times[1:])
    return out
