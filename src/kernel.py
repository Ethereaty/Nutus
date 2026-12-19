import numpy as np
import cv2

__all__ = ["DEFAULTS", "candidate"]

import json
from pathlib import Path

DEFAULTS=json.loads((Path(__file__).resolve().parent/"config.json").read_text())["kernel"]

def _cfg(cfg):
    return DEFAULTS if cfg is None else {**DEFAULTS, **cfg}

def _as_center(v):
    if v is None:
        return None
    if isinstance(v, dict):
        x = v.get("x", v.get("cx", v.get("center_x")))
        y = v.get("y", v.get("cy", v.get("center_y")))
        if x is not None and y is not None:
            return (float(x), float(y))
        if "mask" in v and "x0" in v and "y0" in v:
            m = v["mask"]
            return (float(v["x0"]) + float(m.shape[1]) * 0.5,
                    float(v["y0"]) + float(m.shape[0]) * 0.5)
        return None
    if isinstance(v, (tuple, list, np.ndarray)):
        if len(v) >= 3 and hasattr(v[2], "shape"):
            m = v[2]
            return (float(v[0]) + float(m.shape[1]) * 0.5,
                    float(v[1]) + float(m.shape[0]) * 0.5)
        if len(v) >= 2:
            try:
                return (float(v[0]), float(v[1]))
            except Exception:
                return None
    return None


def _domain(x0,y0,step,h,w,pool,padding):
    cx,cy,rx,ry=pool
    yy,xx=np.ogrid[:h,:w]
    return ((xx*step+x0-cx)/(rx+padding))**2+((yy*step+y0-cy)/(ry+padding))**2<=1

def _measure_local(gray, bg, pool, prev, c, win_override=None):
    s = int(c["scale"])
    H, W = gray.shape[:2]
    win = int(c["local_win"] if win_override is None else win_override)
    win = max(int(c["local_win_min"]), min(win, max(H, W)))
    win_x = min(win, W)
    win_y = min(win, H)

    if prev is None:
        cx = W // 2
        cy = H // 2
    else:
        cx = int(round(prev[0]))
        cy = int(round(prev[1]))

    x0 = max(0, min(W - win_x, cx - win_x // 2))
    y0 = max(0, min(H - win_y, cy - win_y // 2))
    x0 = (x0 // s) * s
    y0 = (y0 // s) * s
    x1 = min(W, x0 + win_x)
    y1 = min(H, y0 + win_y)
    if x1 <= x0 or y1 <= y0:
        return None, prev, "failed", "empty_window", 0.0

    g = gray[y0:y1, x0:x1].astype(np.float32)
    cx0 = x0 // s
    cy0 = y0 // s
    cx1 = min(bg.shape[1], (x1 + s - 1) // s)
    cy1 = min(bg.shape[0], (y1 + s - 1) // s)
    if cx1 <= cx0 or cy1 <= cy0:
        return None, prev, "failed", "no_bg", 0.0

    # Coarse detection can use subsampled data; a wall edge requires aligned native pixels.
    native = bg.shape == gray.shape
    if native:
        bgn = np.asarray(bg[y0:y1,x0:x1],dtype=np.float32)
        bgc = bgn[::s,::s]
    else:
        bgc = bg[cy0:cy1, cx0:cx1].astype(np.float32)
        bgn = np.repeat(np.repeat(bgc,s,axis=0),s,axis=1)
    hh = min(g.shape[0], bgn.shape[0])
    ww = min(g.shape[1], bgn.shape[1])
    if hh <= 0 or ww <= 0:
        return None, prev, "failed", "no_overlap", 0.0
    g = g[:hh, :ww]
    bgn = bgn[:hh, :ww]

    valid = (bgn > float(c["bg_min"])) & (g < float(c["sat_max"]))
    valid &= _domain(x0,y0,1,hh,ww,pool,c["pool_padding"])
    if int(valid.sum()) < int(c["local_min_valid"]):
        return None, prev, "uncertain" if prev is not None else "failed", "low_valid", 0.0

    step=int(c["sample_stride"]); use=valid[::step,::step]
    ratio = g[::step,::step][use] / bgn[::step,::step][use]
    gain = float(np.median(ratio))
    gain = min(float(c["gain_max"]), max(float(c["gain_min"]), gain))
    res = cv2.GaussianBlur((gain*bgn-g)*c["normalized_y_level"]/np.maximum(bgn,1),(0,0),c["blur_sigma"])

    vals = res[::step,::step][use]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = float(c["mad_scale"]) * mad
    high = max(float(c["local_contrast"]), med + float(c["local_k"]) * sigma)
    low = max(float(c["local_low_contrast"]), med + float(c["local_k_low"]) * sigma)
    if high <= low:
        high = low + float(c["local_contrast"])

    gk = int(c["grad_kernel"])
    if gk < 3:
        gk = 3
    if gk % 2 == 0:
        gk += 1
    kk = np.ones((gk, gk), np.uint8)
    grad_c = cv2.dilate(bgc, kk) - cv2.erode(bgc, kk)
    grad_n = (cv2.dilate(bgn,kk)-cv2.erode(bgn,kk)) if native else np.repeat(np.repeat(grad_c,s,axis=0),s,axis=1)[:hh,:ww]

    grad_n=grad_n*c["normalized_y_level"]/np.maximum(bgn,1)
    tol = float(c["rim_base"]) + float(c["rim_grad"]) * grad_n
    weak_thr = low + tol
    seed_thr = high + float(c["rim_seed_grad"]) * grad_n
    peak=float("inf")
    if c["adaptive_contrast"]:
        peak=np.percentile(res[::step,::step][use],c["peak_q"])
        if peak<c["dark_core_contrast"]:
            tol=c["rim_base"]+c["faint_rim_grad"]*grad_n
        weak_thr=np.maximum(med+c["local_k_low"]*sigma,min(low,max(c["weak_min"],peak*c["weak_fraction"])))+tol
        seed_thr=np.maximum(med+c["local_k"]*sigma,min(high,max(c["seed_min"],peak*c["seed_fraction"])))+c["rim_seed_grad"]*grad_n
    weak = (valid & (res > weak_thr)).astype(np.uint8)
    seed = (valid & (res > seed_thr)).astype(np.uint8)

    # Require native support near a coherent dark core when tracing the uncertain ring.
    cxp,cyp,rpx,rpy=pool
    Y,X=np.ogrid[y0:y0+hh,x0:x0+ww]
    ring=np.abs(((X-cxp)/rpx)**2+((Y-cyp)/rpy)**2-1)<2*c["wall_guard_px"]/min(rpx,rpy)
    if ring.any():
        # Require spatial thickness instead of dark pigmentation. Thin rim residuals
        # can remain connected to a worm despite having almost no interior depth.
        depth=cv2.distanceTransform(weak,cv2.DIST_L2,5)
        core=(depth>=c["wall_min_radius"]).astype("uint8")
        if peak>=c["dark_core_contrast"]:
            dark=(seed & (res>c["wall_seed"]+c["rim_seed_grad"]*grad_n)).astype("uint8")
            core &= cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((int(c["wall_core_open_kernel"]),)*2,np.uint8))
        width=2*c["wall_grow"]+1
        reach=cv2.dilate(core,np.ones((width,width),np.uint8))
        weak[ring] &= reach[ring]
        border_signal = any(np.any(boundary & allowed) for boundary,allowed in ((weak[0],ring[0]),(weak[-1],ring[-1]),(weak[:,0],ring[:,0]),(weak[:,-1],ring[:,-1])))
        if native and border_signal:
            active_y,active_x=np.nonzero(ring & (weak!=0))
            if max(np.ptp(active_x),np.ptp(active_y)) >= c['arc_span']:
                sample_y,sample_x=np.nonzero((ring & valid)[::step,::step]); sample_y*=step; sample_x*=step
                def radial(rows,cols):
                    return np.rint((np.hypot((cols+x0-cxp)/rpx,(rows+y0-cyp)/rpy)-1)*min(rpx,rpy)/c['arc_bin']).astype(int)
                bins=radial(sample_y,sample_x); target=radial(active_y,active_x)
                if bins.size:
                    levels=np.zeros(bins.max()-bins.min()+1,np.float32)
                    samples=res[sample_y,sample_x]; order=np.argsort(bins); keys,starts,counts=np.unique(bins[order],return_index=True,return_counts=True)
                    for key,start,count in zip(keys,starts,counts):
                        if count>=c['arc_min_samples']:
                            levels[key-bins.min()]=max(0,np.median(samples[order[start:start+count]])-med)
                    correction=c['arc_gain']*np.interp(target, np.arange(bins.min(),bins.max()+1),levels,left=0,right=0)
                    loc=(active_y,active_x); weak[loc] &= res[loc]-correction>weak_thr[loc]; seed[loc] &= res[loc]-correction>seed_thr[loc]
    lk = int(c["local_close"])
    if lk > 1:
        if lk % 2 == 0:
            lk += 1
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((lk, lk), np.uint8))

    n, lab, st, cents = cv2.connectedComponentsWithStats(
        weak, int(c["connectivity"])
    )
    if n <= 1:
        return None, prev, "uncertain" if prev is not None else "failed", "no_local_component", 0.0

    pos = np.maximum(res, 0.0).ravel()
    sums = np.bincount(lab.ravel(), weights=pos, minlength=n)
    seeds = np.bincount(lab.ravel(), weights=seed.ravel(), minlength=n)

    min_area = float(c["min_area_native"]) * float(c["local_min_area_frac"])
    max_area = float(c["max_area_native"]) * float(c["local_max_area_frac"])

    best = None
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < int(c["min_speck"]):
            continue

        bx = int(st[i, cv2.CC_STAT_LEFT])
        by = int(st[i, cv2.CC_STAT_TOP])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        touches = (bx <= 0 or by <= 0 or bx + bw >= ww or by + bh >= hh)

        amin = min_area * (float(c["border_area_factor"]) if touches else 1.0)
        if area < amin or area > max_area:
            continue
        if int(seeds[i]) < int(c["local_min_seed"]):
            continue

        long_side = max(bw, bh)
        short_side = area / max(long_side,1)
        if (not touches) and long_side < float(c["min_len"]) * float(c["local_min_len_frac"]):
            continue
        if long_side > float(c["max_len"]) * float(c["local_max_len_frac"]):
            continue
        if short_side > float(c["max_width"]) * float(c["local_max_width_frac"]):
            continue

        px = x0 + float(cents[i, 0])
        py = y0 + float(cents[i, 1])
        score = float(sums[i]) * (1.0 + float(c["area_weight"]) * np.sqrt(float(area)))
        score *= float(c["seed_bonus"]) if int(seeds[i]) > 0 else float(c["no_seed_penalty"])

        if prev is not None:
            d = float(np.hypot(px - prev[0], py - prev[1]))
            score *= float(np.exp(-0.5 * (d / max(float(c["prior_sigma"]), 1.0)) ** 2))
            score *= 1.0 - float(c["prior_penalty"]) * min(
                1.0, d / max(float(c["reacquire_radius"]), 1.0)
            )



        if best is None or score > best[0]:
            best = (score, i, area, touches, float(sums[i]), int(seeds[i]), bx, by, bw, bh)

    if best is None:
        return None, prev, "uncertain" if prev is not None else "failed", "no_shape", 0.0

    score, i, area, touches, ssum, scount, bx, by, bw, bh = best
    comp = (lab[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
    patch=res[by:by+bh,bx:bx+bw]
    values=patch[comp>0]
    p25,p50,p75=np.percentile(values,[25,50,75])
    ambiguous_wall = False
    band = ring[by:by+bh,bx:bx+bw]
    if np.any(band & (comp != 0)):
        radius = c['wall_support_radius']
        support = cv2.dilate(seed[by:by+bh,bx:bx+bw], cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
        gradient=grad_n[by:by+bh,bx:bx+bw]
        if max(bw,bh)>=c['arc_span']:
            depth=cv2.distanceTransform(np.pad(comp,1),cv2.DIST_L2,5)[1:-1,1:-1]
            core=(depth>=c['wall_core_radius']).astype('uint8')
            thin=band & (comp!=0) & (cv2.distanceTransform(1-core,cv2.DIST_L2,5)>c['wall_core_reach']) & (patch<p50) & (gradient>c['wall_gradient_to_signal']*patch)
            if thin.any():
                _,_,parts,_=cv2.connectedComponentsWithStats(thin.astype('uint8'),connectivity=8)
                for _,_,span_x,span_y,pixels in parts[1:]:
                    span=max(span_x,span_y)
                    if span>=c['arc_unresolved_span'] and pixels<=span*c['arc_unresolved_width']:
                        ambiguous_wall=True; break
        possible = band & (comp != 0) & (support == 0) & (patch < p25) & (gradient > c['wall_gradient_to_signal']*patch)
        suspect=np.zeros_like(possible)
        if possible.any():
            padded=np.pad(comp,1)
            interior=(cv2.distanceTransform(padded,cv2.DIST_L2,5)[1:-1,1:-1]>=c['wall_core_radius']).astype('uint8')
            possible &= cv2.distanceTransform(1-interior,cv2.DIST_L2,5)>c['wall_core_reach']
            count,labels,stats,_=cv2.connectedComponentsWithStats(possible.astype('uint8'),connectivity=8)
            for label in range(1,count):
                left,top,span_x,span_y,pixels=stats[label]; span=max(span_x,span_y)
                if span>=c['wall_spur_min_length'] and pixels<=c['wall_spur_max_width']*span:
                    view=suspect[top:top+span_y,left:left+span_x]; view |= labels[top:top+span_y,left:left+span_x]==label
        removed = int(suspect.sum())
        if removed > c['wall_ambiguity_fraction']*area:
            ambiguous_wall = True
        elif removed:
            proposal = comp.copy(); proposal[suspect] = 0
            if cv2.connectedComponents(proposal, connectivity=8)[0] == 2:
                comp = proposal; area -= removed
            else:
                ambiguous_wall = True
    # A uniform absorbing object permits a half-height optical edge. Preserve
    # the hysteresis boundary on strongly heterogeneous translucent bodies.
    if p75-p25 < c["plateau_spread"]*p50:
        comp &= (patch >= c["edge_fraction"]*p50).astype(np.uint8)
        nc,labels,stats,cent=cv2.connectedComponentsWithStats(comp,connectivity=8)
        if nc<2:return None,prev,"failed","no_edge_support",0.0
        j=1+int(stats[1:,cv2.CC_STAT_AREA].argmax())
        left,top,bw,bh,area=map(int,stats[j])
        comp=(labels[top:top+bh,left:left+bw]==j).astype(np.uint8)
        bx+=left;by+=top
    if band.any() and not ambiguous_wall:
        for face,vertical,sign,base in ((comp[:,0],True,-1,bx),(comp[:,-1],True,1,bx+comp.shape[1]-1),(comp[0],False,-1,by),(comp[-1],False,1,by+comp.shape[0]-1)):
            indexes=np.flatnonzero(face)
            if len(indexes)<c['tip_face_pixels']:continue
            span=c['tip_corner_width'];oriented=comp.T if vertical else comp;edge=oriented[:span] if sign<0 else oriented[-span:]
            if not (edge[:,:span].all() or edge[:,-span:].all()):continue
            rows=by+indexes if vertical else np.full(len(indexes),base);cols=np.full(len(indexes),base) if vertical else bx+indexes
            active=ring[rows,cols];rows=rows[active];cols=cols[active]
            if len(rows)<c['tip_face_pixels']:continue
            center_y,center_x=int(np.median(rows)),int(np.median(cols));margin=c['tip_wall_context_px']
            surface=bgn[max(0,center_y-margin):center_y+margin+1,max(0,center_x-margin):center_x+margin+1]
            if np.percentile(surface,10)>c['tip_background_ratio']*np.median(bgn[::step,::step][use]):continue
            evidence=np.ones(len(rows),bool);reference=np.maximum(low,c['tip_min_fraction']*res[rows,cols]);
            for offset in c['tip_probe_offsets']:
                rr=rows+(0 if vertical else sign*offset);cc=cols+(sign*offset if vertical else 0)
                if rr.min()<0 or cc.min()<0 or rr.max()>=hh or cc.max()>=ww:evidence[:]=False;break
                evidence &= valid[rr,cc] & (res[rr,cc]>np.maximum(reference,weak_thr[rr,cc]))
            if np.count_nonzero(evidence)>=c['tip_face_pixels']:
                ambiguous_wall=True;break
    mi = (int(x0 + bx), int(y0 + by), comp)
    moms=cv2.moments(comp, binaryImage=True)
    nxt=(mi[0]+moms["m10"]/moms["m00"],mi[1]+moms["m01"]/moms["m00"])
    ok = (not touches) and ssum >= float(c["local_ok_sum"]) and area >= min_area
    status = "ok" if ok else "uncertain"
    if ok:
        reason = "local_ok"
        if ambiguous_wall:
            status,reason = 'uncertain','weak_wall_boundary'
    elif touches:
        reason = "local_border"
    else:
        reason = "local_weak"
    return mi, nxt, status, reason, score


# Each call owns its cache. Reference images and base configuration are fixed
# during candidate(). The only modified local option is the compact-length guard.
from contextvars import ContextVar
_local_results = ContextVar('local_detection_results',default=None)


def _local_detect(gray,bg,pool,prev,c,win_override=None):
    memo=_local_results.get()
    if memo is None or win_override not in c['rescue_windows']:
        return _measure_local(gray,bg,pool,prev,c,win_override)
    key=(id(gray),id(bg),tuple(pool),None if prev is None else tuple(prev),win_override,c['local_min_len_frac'])
    if key not in memo:
        memo[key]=_measure_local(gray,bg,pool,prev,c,win_override)
    return memo[key]


def _coarse_detect(gray, bg, pool, prev, c, conservative_mode=False):
    s = int(c["scale"])
    H, W = gray.shape[:2]
    g = gray[::s, ::s]
    if g.size == 0:
        return None

    original_bg=bg
    if bg.shape == gray.shape:
        bg = bg[::s,::s]
    hh = min(g.shape[0], bg.shape[0])
    ww = min(g.shape[1], bg.shape[1])
    if hh <= 0 or ww <= 0:
        return None

    g = g[:hh, :ww].astype(np.float32)
    b = bg[:hh, :ww].astype(np.float32)

    valid = (b > float(c["bg_min"])) & (g < float(c["sat_max"]))
    valid &= _domain(0,0,s,hh,ww,pool,c["pool_padding"])
    if int(valid.sum()) < int(c["coarse_min_valid"]):
        return None

    ratio = g[valid] / b[valid]
    gain = float(np.median(ratio))
    gain = min(float(c["gain_max"]), max(float(c["gain_min"]), gain))
    res = gain * b - g

    vals = res[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = float(c["mad_scale"]) * mad
    high = max(float(c["coarse_contrast"]), med + float(c["coarse_k"]) * sigma)
    low = max(float(c["coarse_low_floor"]), high * float(c["coarse_hysteresis"]))
    if high <= low:
        high = low + float(c["coarse_contrast"])

    seed = (valid & (res > high)).astype(np.uint8)
    weak = (valid & (res > low)).astype(np.uint8)

    # Find thick dark seeds even when weak support is connected all around a dish.
    # Use the darkest local background reference to discount geometric wall displacement.
    if conservative_mode:
        conservative=gain*cv2.erode(b,np.ones((int(c["coarse_bg_erosion"]),)*2,np.uint8))-g
        seed=(valid & (conservative>high)).astype("uint8")
        strong=cv2.morphologyEx(seed,cv2.MORPH_OPEN,np.ones((int(c["coarse_seed_open"]),)*2,np.uint8))
        weak &= cv2.dilate(strong,np.ones((int(c["coarse_seed_dilate"]),)*2,np.uint8))
    ck = int(c["coarse_close"])
    if ck > 1:
        if ck % 2 == 0:
            ck += 1
        weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))

    n, lab, st, cents = cv2.connectedComponentsWithStats(
        weak, int(c["connectivity"])
    )
    if n <= 1:
        return None

    pos = np.maximum(res, 0.0).ravel()
    sums = np.bincount(lab.ravel(), weights=pos, minlength=n)
    seeds = np.bincount(lab.ravel(), weights=seed.ravel(), minlength=n)

    cand = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < int(c["coarse_min_area"]) or area > int(c["coarse_max_area"]):
            continue

        bx = int(st[i, cv2.CC_STAT_LEFT])
        by = int(st[i, cv2.CC_STAT_TOP])
        bw = int(st[i, cv2.CC_STAT_WIDTH])
        bh = int(st[i, cv2.CC_STAT_HEIGHT])
        touches = (bx <= 0 or by <= 0 or bx + bw >= ww or by + bh >= hh)

        if int(seeds[i]) < int(c["coarse_min_seed"]) and not touches:
            continue

        amin = float(c["coarse_min_area"]) * (
            float(c["border_area_factor"]) if touches else 1.0
        )
        if area < amin:
            continue

        long_n = max(bw, bh) * s
        short_n = area * s*s / max(long_n,1)
        if (not touches) and long_n < float(c["min_len"]) * float(c["coarse_min_len_frac"]):
            continue
        if long_n > float(c["max_len"]) * float(c["coarse_max_len_frac"]):
            continue
        if short_n > float(c["max_width"]) * float(c["coarse_max_width_frac"]):
            continue

        px = float(cents[i, 0]) * s
        py = float(cents[i, 1]) * s

        if prev is not None:
            dprev = float(np.hypot(px - prev[0], py - prev[1]))
            if dprev > float(c["reacquire_radius"]):
                continue

        score = float(sums[i]) * (1.0 + float(c["area_weight"]) * np.sqrt(float(area)))
        score *= float(c["seed_bonus"]) if int(seeds[i]) > 0 else float(c["no_seed_penalty"])

        if prev is not None:
            d = float(np.hypot(px - prev[0], py - prev[1]))
            score *= float(np.exp(-0.5 * (d / max(float(c["prior_sigma"]), 1.0)) ** 2))



        cand.append((
            score, i, area, touches, px, py, bx, by, bw, bh, int(seeds[i])
        ))

    if not cand:
        return None

    cand.sort(key=lambda v: v[0], reverse=True)
    for item in cand[:int(c["top_k"])]:
        score, i, area, touches, px, py, bx, by, bw, bh, scount = item
        win = int(max(
            float(c["local_win_min"]),
            min(float(c["local_win"]), max(bw, bh) * s * c["rediscovery_box_factor"] + 2.0 * float(c["local_margin"]))
        ))
        r = _local_detect(gray, original_bg, pool, (px, py), c, win)
        if r[0] is not None and r[2] in ("ok", "uncertain"):
            return r[0], r[1], r[2], "coarse_" + r[3], max(score, r[4])

        if score >= float(c["coarse_only_score"]) and scount >= int(c["coarse_min_seed"]):
            nx0 = max(0, bx * s)
            ny0 = max(0, by * s)
            nx1 = min(W, (bx + bw) * s)
            ny1 = min(H, (by + bh) * s)
            if nx1 > nx0 and ny1 > ny0:
                comp = (lab[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
                m = np.repeat(np.repeat(comp, s, axis=0), s, axis=1)
                m = m[:ny1 - ny0, :nx1 - nx0]
                return (
                    (int(nx0), int(ny0), m),
                    (float(px), float(py)),
                    "uncertain",
                    "coarse_only",
                    score,
                )

    return None


def _candidate(gray, bg, pool, previous, cfg=None):
    c = _cfg(cfg)
    prev = _as_center(previous)

    if gray is None or bg is None:
        return None, prev, "failed", "empty_input"
    if gray.ndim != 2 or bg.ndim != 2:
        return None, prev, "failed", "bad_shape"

    local_fb = None
    if prev is not None:
        mi, nxt, status, reason, score = _local_detect(gray, bg, pool, prev, c, None)
        if mi is not None and status == "ok":
            return mi, nxt, "ok", reason
        if mi is not None:
            local_fb = (mi, nxt, status, reason, score)

    coarse_res = None
    if prev is None or local_fb is None or bool(c["coarse_on_uncertain"]):
        coarse_res = _coarse_detect(gray, bg, pool, prev, c, True)
        if coarse_res is None or coarse_res[2] != "ok":
            standard = _coarse_detect(gray,bg,pool,prev,c,False)
            if standard is not None and (coarse_res is None or standard[2]=="ok"):
                coarse_res=standard

    if coarse_res is not None:
        mi, nxt, status, reason, score = coarse_res
        if local_fb is not None and local_fb[4] > score * float(c["local_prefer"]):
            return local_fb[0], local_fb[1], local_fb[2], local_fb[3]
        return mi, nxt, status, reason

    if local_fb is not None:
        return local_fb[0], local_fb[1], local_fb[2], local_fb[3]

    if prev is not None:
        return None, prev, "uncertain", "insufficient_evidence"
    return None, None, "failed", "not_found"

def primary_candidate(gray,bg,pool,previous,cfg=None):
    mask,nxt,flag,reason=_candidate(gray,bg,pool,previous,cfg)
    if mask is not None and reason.endswith('local_border'):
        options = _cfg(cfg); ox,oy,old = mask; height,width = old.shape; area=int(old.sum())
        prior_expanded=None
        for window in options['rescue_windows']:
            expanded,center,status,why,_ = _local_detect(gray,bg,pool,nxt,options,window)
            if expanded is None or (status != 'ok' and why != 'local_border'): break
            if status != 'ok': continue
            xx,yy,new = expanded; left,top=max(xx,ox),max(yy,oy)
            right,bottom=min(xx+new.shape[1],ox+width),min(yy+new.shape[0],oy+height)
            if right<=left or bottom<=top: break
            inside=new[top-yy:bottom-yy,left-xx:right-xx]; shared=np.count_nonzero(inside & old[top-oy:bottom-oy,left-ox:right-ox]); new_area=int(new.sum())
            if shared >= area*options['rescue_retained'] and new_area <= area*options['rescue_growth'] and new_area-int(inside.sum()) >= options['rescue_extension'] and np.hypot(center[0]-nxt[0],center[1]-nxt[1]) <= options['rescue_shift']*max(width,height):
                mask,nxt,flag,reason=expanded,center,status,'expanded_supported'
                break
            if shared >= min(area,new_area)*options['rescue_retained'] and new_area<=area*options['rescue_growth'] and np.hypot(center[0]-nxt[0],center[1]-nxt[1])<=options['rescue_shift']*max(width,height):
                if prior_expanded is not None:
                    px,py,prior=prior_expanded; lx,ty=max(px,xx),max(py,yy);rx,by=min(px+prior.shape[1],xx+new.shape[1]),min(py+prior.shape[0],yy+new.shape[0])
                    if rx>lx and by>ty:
                        overlap=np.count_nonzero(prior[ty-py:by-py,lx-px:rx-px] & new[ty-yy:by-yy,lx-xx:rx-xx])
                        if overlap>=options['nested_iou']*(int(prior.sum())+new_area-overlap):
                            mask,nxt,flag,reason=expanded,center,status,'nested_window_agreement'
                prior_expanded=expanded
    if mask is not None and flag=="ok":
        x,y,a=mask
        mu=cv2.moments(a,True)
        cov=np.array([[mu["mu20"],mu["mu11"]],[mu["mu11"],mu["mu02"]]])/max(mu["m00"]-1,1)
        major=4*np.sqrt(max(np.linalg.eigvalsh(cov)[-1],1))
        if mu["m00"]/major < _cfg(cfg)["min_effective_width"]:
            flag,reason="uncertain","narrow_residual"
    return mask,nxt,flag,reason


def _shared(first, second):
    x, y, a = first
    u, v, b = second
    left, top = max(x,u), max(y,v)
    right, bottom = min(x+a.shape[1],u+b.shape[1]), min(y+a.shape[0],v+b.shape[0])
    if right <= left or bottom <= top:
        return 0
    return int(np.count_nonzero(a[top-y:bottom-y,left-x:right-x] & b[top-v:bottom-v,left-u:right-u]))


def _ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,2*radius+1))


def _recover_wide_body(gray, bg, pool, primary, cfg):
    # Search the *whole pool* for the unique, thick, persistent-background deficit.
    # Native erosion of the background discounts small translations of a dark rim.
    if gray.shape != bg.shape:
        return None
    cx,cy,rx,ry = pool
    step=cfg['recovery_sample']
    x=max(0,int(cx-rx-cfg['pool_padding'])//step*step)
    y=max(0,int(cy-ry-cfg['pool_padding'])//step*step)
    u=min(gray.shape[1],int(np.ceil(cx+rx+cfg['pool_padding']))+1)
    v=min(gray.shape[0],int(np.ceil(cy+ry+cfg['pool_padding']))+1)
    b=bg[y:v:step,x:u:step].astype(np.float32)
    g=gray[y:v:step,x:u:step].astype(np.float32)
    valid=_domain(x,y,step,*g.shape,pool,cfg['pool_padding']) & (b>cfg['bg_min'])
    if not valid.any():
        return None
    stride=cfg['sample_stride']
    use=valid[::stride,::stride]
    gain=np.clip(np.median(g[::stride,::stride][use]/b[::stride,::stride][use]),cfg['gain_min'],cfg['gain_max'])
    conservative=(gain*cv2.erode(b,_ellipse(cfg['recovery_bg_erosion']//2))-g)*cfg['normalized_y_level']/np.maximum(b,1)
    positive=(valid & (conservative>cfg['recovery_core_threshold'])).astype('uint8')
    thick=cv2.morphologyEx(positive,cv2.MORPH_OPEN,_ellipse(cfg['recovery_open']//2))
    neighborhoods=cv2.dilate(thick,_ellipse(max(1,cfg['recovery_group_native']//(2*step))))
    count,labels,stats,_=cv2.connectedComponentsWithStats(neighborhoods,connectivity=8)
    choices=[]
    for j in range(1,count):
        l,t,w,h,_=stats[j]
        core=(labels[t:t+h,l:l+w]==j)&(thick[t:t+h,l:l+w]!=0)
        if core.sum()*step**2<cfg['recovery_min_core_area']:
            continue
        depth=cv2.distanceTransform(np.pad(core.view(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        if depth.max()*step<cfg['recovery_min_radius']:
            continue
        strength=np.maximum(conservative[t:t+h,l:l+w]-cfg['recovery_core_threshold'],0)*core
        ry0,rx0=np.nonzero(core)
        weights=strength[ry0,rx0]
        mass=float(weights.sum())
        if mass:
            center=(x+step*(l+np.average(rx0,weights=weights)),y+step*(t+np.average(ry0,weights=weights)))
            choices.append((mass,center,x+(l+rx0)*step,y+(t+ry0)*step))
    choices.sort(key=lambda q:-q[0])
    if not choices or (len(choices)>1 and choices[0][0]<cfg['recovery_dominance']*choices[1][0]):
        return None
    _,center,xs,ys=choices[0]
    # A compact contracted animal can pass equivalent-width and core-area tests
    # even though its long axis is shorter than an extended animal.
    local_options={**cfg,'local_min_len_frac':min(cfg['local_min_len_frac'],cfg['recovery_compact_min_widths']*cfg['recovery_min_width']/cfg['min_len'])}
    proposals=[]
    for window in cfg['recovery_windows']:
        m,_,flag,_,_=_local_detect(gray,bg,pool,center,local_options,window)
        if m is None or flag!='ok':
            return None
        l,t,a=m
        inside=(xs>=l)&(ys>=t)&(xs<l+a.shape[1])&(ys<t+a.shape[0])
        if a[ys[inside]-t,xs[inside]-l].sum()<cfg['recovery_core_overlap']*len(xs):
            return None
        area=int(a.sum())
        moments=cv2.moments(a,True)
        covariance=np.array([[moments['mu20'],moments['mu11']],[moments['mu11'],moments['mu02']]])/max(area-1,1)
        major=4*np.sqrt(max(np.linalg.eigvalsh(covariance)[-1],1))
        if area<cfg['recovery_min_area_ratio']*int(primary[2].sum()) or area/major<cfg['recovery_min_width']:
            return None
        proposals.append(m)
    common=_shared(*proposals)
    union=sum(int(p[2].sum()) for p in proposals)-common
    return proposals[-1] if common>=cfg['recovery_iou']*union else None


def _flat_tips(mask, cfg):
    h,w=mask.shape
    faces=[]
    corner=cfg['tip_corner_width']
    for axis,sign in ((0,-1),(0,1),(1,-1),(1,1)):
        view=mask if axis==0 else mask.T
        edge=view[:corner] if sign<0 else view[-corner:]
        ids=np.flatnonzero(view[0 if sign<0 else -1])
        if len(ids)>=cfg['tip_face_pixels'] and (edge[:,:corner].all() or edge[:,-corner:].all()):
            faces.append((axis,sign,ids))
    return faces


def _registered_tip_signals(g,b,native,pool,origin,cfg):
    # Fit wall-normal alignment outside the animal on each flanking half of the
    # observed rim. Both independently fitted backgrounds must support extension.
    cx,cy,rx,ry=pool
    x,y=origin
    h,w=b.shape
    yy,xx=np.ogrid[:h,:w]
    nx=(x+w/2-cx)/rx**2
    ny=(y+h/2-cy)/ry**2
    length=np.hypot(nx,ny)
    if length==0:return []
    nx,ny=nx/length,ny/length
    tangent=-ny*(xx-w/2)+nx*(yy-h/2)
    step=cfg['tip_registration_limit']
    selector=cv2.dilate(native,_ellipse(cfg['tip_refine_max_reach']))==0
    sample=selector & (b>cfg['bg_min'])
    if not sample.any():return []
    gain=np.clip(np.median(g[sample]/b[sample]),cfg['gain_min'],cfg['gain_max'])
    dx=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3)/8
    dy=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3)/8
    gradient=np.abs(nx*dx+ny*dy)
    core=sample & (gradient>=cfg['tip_registration_gradient'])
    core[:step+2]=False;core[-step-2:]=False;core[:,:step+2]=False;core[:,-step-2:]=False
    def sample_shift(rows,cols,t):
        ys=rows+ny*t;xs=cols+nx*t
        rr,cc=np.floor(ys).astype(int),np.floor(xs).astype(int)
        fy,fx=ys-rr,xs-cc
        return (1-fy)*((1-fx)*b[rr,cc]+fx*b[rr,cc+1])+fy*((1-fx)*b[rr+1,cc]+fx*b[rr+1,cc+1])
    shifts=[]
    for half in (tangent<0,tangent>=0):
        rows,cols=np.nonzero(core & half)
        if len(rows)<cfg['tip_registration_samples']:return []
        # Uniform sub-sampling preserves the full flank for the robust fit.
        every=max(1,len(rows)//cfg['tip_registration_sample_target'])
        rows,cols=rows[::every],cols[::every]
        raw=g[rows,cols]
        candidates=np.arange(-step,step+.01,cfg['tip_registration_increment'])
        error=np.array([np.median(np.abs(raw-gain*sample_shift(rows,cols,t))) for t in candidates])
        best=int(np.argmin(error))
        if best==0 or best==len(candidates)-1 or error[best]>cfg['tip_registration_max_error']:return []
        shifts.append(candidates[best])
    if abs(shifts[0]-shifts[1])>cfg['tip_registration_disagreement']:return []
    out=[]
    for shift in shifts:
        affine=np.array([[1,0,nx*shift],[0,1,ny*shift]],np.float32)
        reference=cv2.warpAffine(b,affine,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        value=(gain*reference-g)*cfg['normalized_y_level']/np.maximum(reference,1)
        guard=cfg['tip_registration_uncertainty']*gradient*cfg['normalized_y_level']/np.maximum(reference,1)
        out.append((cv2.GaussianBlur(value-guard,(0,0),cfg['blur_sigma'])>cfg['tip_support_contrast']).astype('uint8'))
    return out


def _complete_tip(gray,bg,pool,primary,cfg,registered=False):
    if bg.shape!=gray.shape:
        return None
    x,y,mask=primary
    faces=_flat_tips(mask,cfg)
    if not faces:
        return None
    h,w=mask.shape
    pad=cfg['tip_refine_halo']
    if min(x,y)<pad or x+w+pad>bg.shape[1] or y+h+pad>bg.shape[0]:
        return None
    b=bg[y-pad:y+h+pad,x-pad:x+w+pad].astype(np.float32)
    g=gray[y-pad:y+h+pad,x-pad:x+w+pad].astype(np.float32)
    native=np.pad(mask,pad)
    outside=cv2.dilate(native,_ellipse(cfg['tip_wall_context_px']))==0
    sample=outside & (b>cfg['bg_min'])
    if not np.any(sample):
        return None
    gain=np.clip(np.median(g[sample]/b[sample]),cfg['gain_min'],cfg['gain_max'])
    if registered:
        signals=_registered_tip_signals(g,b,native,pool,(x-pad,y-pad),cfg)
        if len(signals)!=2:return None
    else:
        signals=[]
        for radius in cfg['tip_support_bg_radii']:
            signal=(gain*cv2.erode(b,_ellipse(radius))-g)*cfg['normalized_y_level']/np.maximum(b,1)
            signals.append((cv2.GaussianBlur(signal,(0,0),cfg['blur_sigma'])>cfg['tip_support_contrast']).astype('uint8'))
    additions=[]
    for strong in signals:
        add=np.zeros_like(native)
        for axis,sign,ids in faces:
            oriented=strong if axis==0 else strong.T
            n_oriented=native if axis==0 else native.T
            face=pad+(0 if sign<0 else (h if axis==0 else w)-1)
            size=cfg['tip_refine_max_reach']; margin=cfg['tip_face_pixels']
            t,bottom=(face-size,face+1) if sign<0 else (face,face+size+1)
            l,r=max(0,pad+ids[0]-margin),min(oriented.shape[1],pad+ids[-1]+margin+1)
            sub=oriented[t:bottom,l:r]
            _,labels,_,_=cv2.connectedComponentsWithStats(sub,connectivity=8)
            touching=labels[face-t,pad+ids-l]
            keep=np.unique(touching[touching>0])
            if not keep.size:
                continue
            ext=np.isin(labels,keep)
            if ext[0 if sign<0 else -1].any() or ext[:,0].any() or ext[:,-1].any():
                return None
            view=add if axis==0 else add.T
            view[t:bottom,l:r] |= ext & (n_oriented[t:bottom,l:r]==0)
        additions.append(add)
    liberal,strict=(additions[0] | additions[1],additions[0] & additions[1]) if registered else additions
    n=int(liberal.sum()); definite=int(strict.sum())
    if definite<cfg['tip_refine_min_add'] or definite<cfg['tip_refine_agreement']*n or n>cfg['tip_refine_max_fraction']*int(mask.sum()):
        return None
    combined=native | strict
    l,t,new_w,new_h=cv2.boundingRect(combined)
    result=combined[t:t+new_h,l:l+new_w]
    if _flat_tips(result,cfg):
        return None
    return x-pad+l,y-pad+t,result


def _native_tip_edges(gray,primary,corrected,cfg):
    # A registered contour can extend along a dark rim even if one edge is
    # optically hidden. Require contrast in the actual movie on both sides.
    x,y,a=corrected;ox,oy,old=primary;h,w=a.shape
    pad=cfg['tip_raw_probe']+2
    if min(x,y)<pad or x+w+pad>gray.shape[1] or y+h+pad>gray.shape[0]:return False
    image=gray[y-pad:y+h+pad,x-pad:x+w+pad].astype(np.float32)
    image=cv2.GaussianBlur(image,(0,0),cfg['blur_sigma'])
    shape=np.pad(a,pad)
    smooth=cv2.GaussianBlur(shape.astype(np.float32),(0,0),cfg['blur_sigma'])
    dx=-cv2.Sobel(smooth,cv2.CV_32F,1,0);dy=-cv2.Sobel(smooth,cv2.CV_32F,0,1)
    magnitude=np.maximum(np.hypot(dx,dy),1e-6);dx/=magnitude;dy/=magnitude
    edge=shape & (1-cv2.erode(shape,np.ones((3,3),np.uint8)))
    rows,cols=np.nonzero(edge);world_x=x+cols-pad;world_y=y+rows-pad
    faces_checked=0
    for axis,sign,_ in _flat_tips(old,cfg):
        moved=world_y if axis==0 else world_x
        start=(oy if axis==0 else ox)+(0 if sign<0 else old.shape[axis]-1)
        outer=(moved-start)*sign>=cfg['tip_raw_probe']
        if not outer.any():continue
        faces_checked+=1
        lateral=dx[rows,cols] if axis==0 else dy[rows,cols]
        for direction in (-1,1):
            side=outer & (lateral*direction>=cfg['tip_raw_side_normal'])
            if side.sum()<cfg['tip_raw_min_samples']:return False
            r,c=rows[side],cols[side]
            sx=np.rint(dx[r,c]*cfg['tip_raw_probe']).astype(int)
            sy=np.rint(dy[r,c]*cfg['tip_raw_probe']).astype(int)
            contrast=image[r+sy,c+sx]-image[r-sy,c-sx]
            if np.mean(contrast>=cfg['tip_raw_min_contrast'])<cfg['tip_raw_supported_fraction']:return False
    return faces_checked>0


def refine(gray,bg,pool,mask,flag,reason,cfg=None):
    if mask is None or flag!='uncertain':
        return mask,flag,reason
    cfg=_cfg(cfg)
    if reason=='narrow_residual':
        recovered=_recover_wide_body(gray,bg,pool,mask,cfg)
        if recovered is not None:
            return recovered,'ok','native_body_reacquired'
    if reason.endswith('weak_wall_boundary'):
        corrected=_complete_tip(gray,bg,pool,mask,cfg)
        if corrected is None:
            corrected=_complete_tip(gray,bg,pool,mask,cfg,registered=True)
            if corrected is not None and not _native_tip_edges(gray,mask,corrected,cfg):
                return corrected,'uncertain','registered_tip_outline'
        if corrected is not None:
            return corrected,'ok','native_tip_completed'
    return mask,flag,reason


def previous_candidate(gray,bg,pool,previous,cfg=None):
    mask,track_state,flag,reason=primary_candidate(gray,bg,pool,previous,cfg)
    mask,flag,reason=refine(gray,bg,pool,mask,flag,reason,cfg)
    # Subsequent primary localization has its own state. A frame-local output
    # correction cannot propagate an unverified switch to the next observation.
    return mask,track_state,flag,reason


def needs_long_check(x,y,w,h,pool,flag,reason,cfg):
    if reason.endswith('local_border') and flag=='uncertain':
        return True
    span=max(w,h)
    if flag!='ok' or not reason.endswith('local_ok') or span<cfg['long_window_fraction']*cfg['local_win']:
        return False
    cx,cy,rx,ry=pool
    d=abs(np.hypot((x+w/2-cx)/rx,(y+h/2-cy)/ry)-1)*min(rx,ry)
    return d<=cfg['wall_guard_px']+cfg['long_center_band_fraction']*span


def _strong_native_tissue(gray,bg,bounds,cfg):
    l,t,r,b=bounds
    raw=gray[t:b,l:r].astype(np.float32);background=bg[t:b,l:r].astype(np.float32)
    st=cfg['sample_stride'];bc=background[::st,::st];good=bc>cfg['bg_min']
    if not good.any():return np.zeros(raw.shape,np.uint8)
    gain=np.clip(np.median(raw[::st,::st][good]/bc[good]),cfg['gain_min'],cfg['gain_max'])
    # Shift-insensitive foreground, independent of the radial-window fit.
    darker=cv2.erode(background,_ellipse(cfg['long_signal_radius']))
    residual=(gain*darker-raw)*cfg['normalized_y_level']/np.maximum(background,1)
    return cv2.morphologyEx((residual>cfg['long_signal_contrast']).astype('uint8'),cv2.MORPH_OPEN,_ellipse(cfg['long_signal_radius']))


def _full_window_border(gray,bg,pool,m,flag,why,cfg=None):
    if m is None or bg.shape!=gray.shape:return m,flag,why
    c=_cfg(cfg);x,y,old=m;h,w=old.shape
    if not needs_long_check(x,y,w,h,pool,flag,why,c):return m,flag,why
    strip=c['long_exterior_strip'];H,W=gray.shape
    if not why.endswith('local_border'):
        if w>=h:
            rois=[(max(0,x-strip),max(0,y-strip),x,min(H,y+h+strip)),(x+w,max(0,y-strip),min(W,x+w+strip),min(H,y+h+strip))]
        else:
            rois=[(max(0,x-strip),max(0,y-strip),min(W,x+w+strip),y),(max(0,x-strip),y+h,min(W,x+w+strip),min(H,y+h+strip))]
        if not any(r>l and b>t and _strong_native_tissue(gray,bg,(l,t,r,b),c).sum()>=c['long_exterior_min_count'] for l,t,r,b in rois):
            return m,flag,why
    moments=cv2.moments(old,True);area=int(moments['m00'])
    center=(x+moments['m10']/area,y+moments['m01']/area)
    alternatives=[]
    for win in c['rescue_windows']:
        new,nxt,state,_,_=_local_detect(gray,bg,pool,center,c,win)
        if new is None or state!='ok' or _shared(m,new)<c['long_min_retained']*area:return m,flag,why
        if np.hypot(nxt[0]-center[0],nxt[1]-center[1])>c['rescue_shift']*max(w,h):return m,flag,why
        alternatives.append(new)
    common=_shared(*alternatives);size=[int(p[2].sum()) for p in alternatives]
    if common<c['long_nested_iou']*(sum(size)-common):return m,flag,why
    u,v,a=alternatives[-1];hh,ww=a.shape
    l,t=max(u,x),max(v,y);r,b=min(u+ww,x+w),min(v+hh,y+h)
    outside=a.copy()
    if r>l and b>t:outside[t-v:b-v,l-u:r-u]=0
    count=int(outside.sum())
    if count<c['long_exterior_min_count'] or size[-1]<=area:return m,flag,why
    evidence=_strong_native_tissue(gray,bg,(u,v,u+ww,v+hh),c)
    supported=int(np.count_nonzero(outside & evidence))
    if supported<max(c['long_exterior_min_count'],c['long_exterior_fraction']*count):return m,flag,why
    return alternatives[-1],'ok','two_windows_native_extension'


_exterior_results = ContextVar('native_exterior_results', default=None)


def _connected_exterior(gray,bg,mask,c):
    memo = _exterior_results.get()
    if memo is None:
        return _find_connected_exterior(gray,bg,mask,c)
    key = (mask[0],mask[1],id(mask[2]))
    if key not in memo:
        memo[key] = _find_connected_exterior(gray,bg,mask,c)
    return memo[key]


def _find_connected_exterior(gray,bg,mask,c):
    x,y,a=mask;h,w=a.shape;H,W=gray.shape;strip=c['long_exterior_strip']
    if w>=h:
        boxes=[(x-strip,y-strip,x+strip,y+h+strip,x,-1),(x+w-strip,y-strip,x+w+strip,y+h+strip,x+w-1,1)]
    else:
        boxes=[(x-strip,y-strip,x+w+strip,y+strip,y,-1),(x-strip,y+h-strip,x+w+strip,y+h+strip,y+h-1,1)]
    reach=max(c['long_signal_radius'],c['long_connected_width_fraction']*int(a.sum())/max(w,h))
    for l,t,r,b,edge,sign in boxes:
        l,t,r,b=max(l,0),max(t,0),min(r,W),min(b,H)
        if r<=l or b<=t:continue
        tissue=_strong_native_tissue(gray,bg,(l,t,r,b),c)
        if int(tissue.sum())<2*c['long_exterior_min_count']:continue
        _,labels,_,_=cv2.connectedComponentsWithStats(tissue,connectivity=8)
        xx,yy=max(l,x),max(t,y);ee,ff=min(r,x+w),min(b,y+h)
        if ee<=xx or ff<=yy:continue
        left=labels[yy-t:ff-t,xx-l:ee-l][a[yy-y:ff-y,xx-x:ee-x]!=0]
        hit,counts=np.unique(left[left>0],return_counts=True)
        hit=hit[counts>=c['long_exterior_min_count']]
        if not hit.size:continue
        valid=(np.arange(l,r)-edge)*sign>=reach if w>=h else (np.arange(t,b)-edge)*sign>=reach
        end=labels[:,valid] if w>=h else labels[valid,:]
        if any(np.count_nonzero(end==i)>=c['long_exterior_min_count'] for i in hit):
            return True
    return False


def _rect_proposal(gray,bg,pool,m,center,c,fraction,margin):
    x,y,a=m;h,w=a.shape;H,W=gray.shape
    padx=max(margin,int(np.ceil(fraction*w)));pady=max(margin,int(np.ceil(fraction*h)))
    step=int(np.lcm(c['scale'],c['sample_stride']))
    l=max(0,(x-padx)//step*step);t=max(0,(y-pady)//step*step)
    r=min(W,((x+w+padx+step-1)//step)*step);b=min(H,((y+h+pady+step-1)//step)*step)
    subpool=(pool[0]-l,pool[1]-t,pool[2],pool[3])
    # Independent rectangular contexts retain curvature while
    # avoiding examination of the empty corners of a 1600-pixel square.
    q,z,state,_,_=_measure_local(gray[t:b,l:r],bg[t:b,l:r],subpool,(center[0]-l,center[1]-t),c,max(r-l,b-t))
    if q is None or state!='ok':return None
    return (q[0]+l,q[1]+t,q[2]),(z[0]+l,z[1]+t)


def refine_long(gray,bg,pool,m,flag,why,cfg=None):
    if m is None or bg.shape!=gray.shape:return m,flag,why
    c=_cfg(cfg);x,y,a=m;h,w=a.shape
    if not needs_long_check(x,y,w,h,pool,flag,why,c):return m,flag,why
    if why.endswith('local_border'):
        return _full_window_border(gray,bg,pool,m,flag,why,c)
    if not _connected_exterior(gray,bg,m,c):return m,flag,why
    mom=cv2.moments(a,True);area=int(mom['m00'])
    center=(x+mom['m10']/area,y+mom['m01']/area)
    proposals=[]
    for f,pad in zip(c['long_rect_padding_fractions'],c['long_rect_min_padding']):
        proposal=_rect_proposal(gray,bg,pool,m,center,c,f,pad)
        if proposal is None:return m,flag,why
        q,loc=proposal;u,v,bits=q;hh,ww=bits.shape
        if np.hypot(loc[0]-center[0],loc[1]-center[1])>c['rescue_shift']*max(w,h):return m,flag,why
        if _shared(m,q)<c['long_min_retained']*area or int(bits.sum())<(1+c['long_min_area_gain'])*area:return m,flag,why
        l,t=max(u,x),max(v,y);r,b=min(u+ww,x+w),min(v+hh,y+h)
        outside=bits.copy()
        if r>l and b>t:outside[t-v:b-v,l-u:r-u]=0
        n=int(outside.sum())
        if n<max(c['long_exterior_min_count'],c['long_min_added_fraction']*area):return m,flag,why
        proposals.append(q)
    common=_shared(*proposals)
    if common<c['long_nested_iou']*(sum(int(q[2].sum()) for q in proposals)-common):return m,flag,why
    evidence=_strong_native_tissue(gray,bg,(u,v,u+ww,v+hh),c)
    supported=int(np.count_nonzero(outside & evidence))
    if supported<max(c['long_exterior_min_count'],c['long_exterior_fraction']*n):return m,flag,why
    return proposals[-1],'ok','two_rectangles_native_extension'


def needs_adaptive_check(x,y,w,h,pool,flag,reason,c):
    if flag=='uncertain' and reason.endswith('local_border'):
        return True
    reach = c['local_win'] - c['adaptive_margin_strips']*c['long_exterior_strip']
    return max(w,h)>=reach and needs_long_check(x,y,w,h,pool,flag,reason,c)


def refine_adaptive(gray,bg,pool,mask,flag,reason,cfg=None):
    """Confirm the full contour in two contexts when the first rescue window still clips it."""
    if mask is None or bg.shape!=gray.shape:
        return mask,flag,reason
    c = _cfg(cfg)
    x,y,bits = mask
    h,w = bits.shape
    if not needs_adaptive_check(x,y,w,h,pool,flag,reason,c):
        return mask,flag,reason
    if flag=='ok' and not _connected_exterior(gray,bg,mask,c):
        return mask,flag,reason

    mom = cv2.moments(bits,True)
    area = int(mom['m00'])
    center = (x+mom['m10']/area,y+mom['m01']/area)
    wide,loc,state,_,_ = _local_detect(gray,bg,pool,center,c,max(c['rescue_windows']))
    if wide is None or state!='ok':
        return mask,flag,reason
    new_area = int(wide[2].sum())
    if (new_area<(1+c['long_min_area_gain'])*area or
        _shared(mask,wide)<c['long_min_retained']*area or
        np.hypot(loc[0]-center[0],loc[1]-center[1])>c['rescue_shift']*max(w,h)):
        return mask,flag,reason

    # Center disposition and crop shape are set by the newly measured entire animal.
    confirm = _rect_proposal(gray,bg,pool,wide,loc,c,
                             c['long_rect_padding_fractions'][0],c['long_rect_min_padding'][-1])
    if confirm is None:
        return mask,flag,reason
    rect,rect_center = confirm
    rect_area = int(rect[2].sum())
    common = _shared(wide,rect)
    if (common<c['long_nested_iou']*(new_area+rect_area-common) or
        _shared(mask,rect)<c['long_min_retained']*area or
        np.hypot(rect_center[0]-center[0],rect_center[1]-center[1])>c['rescue_shift']*max(w,h)):
        return mask,flag,reason
    u,v,body = rect
    height,width = body.shape
    outside = body.copy()
    l,t = max(x,u),max(y,v)
    r,b = min(x+w,u+width),min(y+h,v+height)
    if r>l and b>t:
        outside[t-v:b-v,l-u:r-u] = 0
    extra = int(outside.sum())
    if extra<max(c['long_exterior_min_count'],c['long_min_added_fraction']*area):
        return mask,flag,reason
    strong = _strong_native_tissue(gray,bg,(u,v,u+width,v+height),c)
    if np.count_nonzero(outside & strong)<max(c['long_exterior_min_count'],c['long_exterior_fraction']*extra):
        return mask,flag,reason
    return rect,'ok','recentered_native_extension'


def candidate(gray,bg,pool,previous,cfg=None):
    token=_local_results.set({})
    exterior_token=_exterior_results.set({})
    try:
        mask,track_state,flag,reason=previous_candidate(gray,bg,pool,previous,cfg)
        mask,flag,reason=refine_long(gray,bg,pool,mask,flag,reason,cfg)
        mask,flag,reason=refine_adaptive(gray,bg,pool,mask,flag,reason,cfg)
        return mask,track_state,flag,reason
    finally:
        _exterior_results.reset(exterior_token)
        _local_results.reset(token)
