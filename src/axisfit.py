import numpy as np
import cv2
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

try:
    from skimage.morphology import skeletonize
except Exception:
    skeletonize = None

N_POINTS = 50


def _as_binary_mask(mask):
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim != 2:
        return None
    return (arr > 0).astype(np.uint8)


def _main_component(mask):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return None, "empty_mask"
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return None, "empty_mask"
    order = np.argsort(areas)[::-1]
    main_idx = int(order[0]) + 1
    main_area = int(areas[order[0]])
    if main_area < 3:
        return None, "tiny_mask"
    if len(areas) > 1:
        return None, "multiple_components"
    working = (labels == main_idx).astype(np.uint8)
    return working, "ok"


def _resample(points, n=N_POINTS):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 2:
        return None
    if pts.shape[0] == 1:
        return np.repeat(pts, n, axis=0)
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(s[-1])
    if total <= 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    u = np.linspace(0.0, total, int(n))
    x = np.interp(u, s, pts[:, 0])
    y = np.interp(u, s, pts[:, 1])
    return np.stack([x, y], axis=1)


def _length(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _scale_to_length(points, target):
    pts = np.asarray(points, dtype=np.float64).copy()
    cur = _length(pts)
    if cur <= 1e-9 or target <= 1e-9:
        return pts
    c = np.mean(pts, axis=0)
    return c + (pts - c) * (float(target) / cur)


def _normals(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.zeros_like(pts)
    t = np.gradient(pts, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-9] = 1.0
    return n / ln[:, None]


def _orient_to_prior(path, prior):
    if path is None:
        return None
    p = np.asarray(path, dtype=np.float64)
    q = np.asarray(prior, dtype=np.float64)
    if p.shape != q.shape:
        return p
    d1 = float(np.mean(np.linalg.norm(p - q, axis=1)))
    d2 = float(np.mean(np.linalg.norm(p[::-1] - q, axis=1)))
    if d2 < d1 - 1e-12:
        return p[::-1].copy()
    return p


def _centered_mean_distance(path, prior):
    p = np.asarray(path, dtype=np.float64)
    q = np.asarray(prior, dtype=np.float64)
    if p.shape != q.shape:
        return float("inf")
    pc = p - np.mean(p, axis=0)
    qc = q - np.mean(q, axis=0)
    return float(np.mean(np.linalg.norm(pc - qc, axis=1)))


def _mask_sample_bool(mask, pts):
    h, w = mask.shape
    x = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, w - 1)
    y = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, h - 1)
    return (mask[y, x] > 0) & (pts[:,0] >= 0) & (pts[:,0] < w) & (pts[:,1] >= 0) & (pts[:,1] < h)


def _extend_endpoints(path, mask, ref_length, max_frac=0.12):
    pts = np.asarray(path, dtype=np.float64)
    if pts.shape[0] < 2:
        return pts.copy()
    h, w = mask.shape
    max_ext = float(max_frac) * float(ref_length)

    def extend_one(p0, p1):
        v = p0 - p1
        nv = np.linalg.norm(v)
        if nv < 1e-9:
            return p0.copy()
        v = v / nv
        step = 0.5
        last = p0.copy()
        dist = 0.0
        while dist + step <= max_ext + 1e-9:
            dist += step
            q = p0 + v * dist
            x = int(round(q[0]))
            y = int(round(q[1]))
            if x < 0 or y < 0 or x >= w or y >= h:
                break
            if mask[y, x] == 0:
                break
            last = q
        return last

    out = pts.copy()
    out[0] = extend_one(pts[0], pts[1])
    out[-1] = extend_one(pts[-1], pts[-2])
    return out


def _coverage_fraction(path, mask, dt):
    h, w = mask.shape
    canvas = np.zeros((h, w), dtype=np.uint8)
    for p in np.asarray(path, dtype=np.float64):
        x = int(round(p[0]))
        y = int(round(p[1]))
        if x < 0 or y < 0 or x >= w or y >= h:
            continue
        if mask[y, x] == 0:
            continue
        r = 1.6 * float(dt[y, x])
        ri = int(np.ceil(r))
        if ri < 1:
            ri = 1
        ri = min(ri, max(h, w))
        cv2.circle(canvas, (x, y), ri, 255, -1, lineType=cv2.LINE_8)
    denom = int(np.count_nonzero(mask))
    if denom <= 0:
        return 0.0
    covered = int(np.count_nonzero((mask > 0) & (canvas > 0)))
    return float(covered) / float(denom)


def _prior_distance_image(prior, shape):
    h, w = shape
    canvas = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(np.asarray(prior, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, 255, 1, lineType=cv2.LINE_8)
    if int(np.count_nonzero(canvas)) == 0:
        return np.zeros((h, w), dtype=np.float32)
    inv = (canvas == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    return dist.astype(np.float32)


def _validate_candidate(path, mask, dt, prior, ref_length):
    if path is None:
        return False, "none", 0.0
    p = np.asarray(path, dtype=np.float64)
    if p.shape != (N_POINTS, 2) or not np.all(np.isfinite(p)):
        return False, "invalid_path", 0.0

    length = _length(p)
    lo = 0.70 * float(ref_length)
    hi = 1.40 * float(ref_length)
    if length < lo - 1e-6:
        return False, "short_length", 0.0
    if length > hi + 1e-6:
        return False, "long_length", 0.0

    dense_n = max(200, int(np.ceil(4.0 * length)))
    dense_n = min(dense_n, 2000)
    dense = _resample(p, dense_n)
    inside = float(np.mean(_mask_sample_bool(mask, dense)))
    if inside < 0.98 - 1e-9:
        return False, "inside_fraction", 0.0

    centered_disp = float(np.linalg.norm(p-prior,axis=1).mean())
    if not np.isfinite(centered_disp) or centered_disp > 0.18 * float(ref_length) + 1e-6:
        return False, "centered_movement", 0.0

    ep_disp = max(
        float(np.linalg.norm(p[0] - prior[0])),
        float(np.linalg.norm(p[-1] - prior[-1])),
    )
    if ep_disp > 0.30 * float(ref_length) + 1e-6:
        return False, "endpoint_displacement", 0.0

    h, w = mask.shape
    boundary_tol = max(3.0, 0.10 * float(ref_length))

    def endpoint_dt(pt):
        x = int(round(pt[0]))
        y = int(round(pt[1]))
        if x < 0 or y < 0 or x >= w or y >= h:
            return -1.0
        if mask[y, x] == 0:
            return -1.0
        return float(dt[y, x])

    e0 = endpoint_dt(p[0])
    e1 = endpoint_dt(p[-1])
    if e0 < 0.0 or e1 < 0.0:
        return False, "endpoint_outside", 0.0
    if e0 > boundary_tol + 1e-6 or e1 > boundary_tol + 1e-6:
        return False, "endpoint_not_boundary", 0.0

    covered = _coverage_fraction(p, mask, dt)
    if covered < 0.75 - 1e-9:
        return False, "coverage", 0.0

    mean_disp = float(np.mean(np.linalg.norm(p - prior, axis=1)))
    lref = max(float(ref_length), 1e-6)
    term_disp = float(np.exp(-mean_disp / (0.15 * lref)))
    term_len = float(np.exp(-abs(np.log(max(length, 1e-9) / lref)) / 0.25))
    q = float(np.mean([covered, inside, term_disp, term_len]))
    if q < 0.72 - 1e-9:
        return False, "low_quality", q
    return True, "ok", q


def _deformable_candidate(mask, dt, prior, ref_length):
    h, w = mask.shape
    path = _resample(prior, N_POINTS)
    if path is None or _length(path) <= 1e-9:
        return None, "bad_prior_length"

    lo = 0.70 * float(ref_length)
    hi = 1.40 * float(ref_length)
    l0 = _length(path)
    target_l0 = float(np.clip(l0, lo, hi))
    if abs(target_l0 - l0) > 1e-6:
        path = _scale_to_length(path, target_l0)
        path = _resample(path, N_POINTS)

    prior_dist = _prior_distance_image(prior, (h, w))
    offsets = np.arange(-3.0, 3.0 + 1e-9, 0.5, dtype=np.float64)

    for _ in range(5):
        normals = _normals(path)
        coords = path[:, None, :] + normals[:, None, :] * offsets[None, :, None]
        xs = coords[:, :, 0]
        ys = coords[:, :, 1]

        dt_s = map_coordinates(
            dt.astype(np.float32), [ys, xs], order=1, mode="constant", cval=0.0
        )
        mask_s = map_coordinates(
            (mask > 0).astype(np.float32),
            [ys, xs],
            order=0,
            mode="constant",
            cval=0.0,
        )
        pd_s = map_coordinates(
            prior_dist, [ys, xs], order=1, mode="constant", cval=0.0
        )

        score = dt_s - 0.10 * (offsets[None, :] ** 2) - 0.02 * pd_s
        score = score - 20.0 * (mask_s < 0.5)
        best = np.argmax(score, axis=1)
        off = offsets[best]
        new_path = path + normals * off[:, None]

        valid = _mask_sample_bool(mask, new_path)
        if not np.all(valid):
            new_path = new_path.copy()
            new_path[~valid] = path[~valid]

        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
        kernel /= kernel.sum()
        smoothed = np.empty_like(new_path)
        for d in range(2):
            v = np.pad(new_path[:, d], (2, 2), mode="edge")
            smoothed[:, d] = np.convolve(v, kernel, mode="valid")

        valid = _mask_sample_bool(mask, smoothed)
        if not np.all(valid):
            smoothed[~valid] = new_path[~valid]

        cur_l = _length(smoothed)
        if cur_l > 1e-9:
            target = float(np.clip(cur_l, lo, hi))
            target = float(np.clip(0.5 * (target + target_l0), lo, hi))
            if abs(target - cur_l) > 1e-6:
                smoothed = _scale_to_length(smoothed, target)

        path = _resample(smoothed, N_POINTS)
        if path is None:
            return None, "degenerate"

    path = _extend_endpoints(path, mask, ref_length, max_frac=0.12)
    path = _resample(path, N_POINTS)
    if path is None:
        return None, "degenerate"
    path = _orient_to_prior(path, prior)
    return path, "ok"


def _build_skeleton_graph(skel_roi, prior_dist, ref_length):
    h, w = skel_roi.shape
    ys, xs = np.nonzero(skel_roi)
    n = len(ys)
    if n == 0:
        return None, None

    idx_map = -np.ones((h, w), dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)

    rows = []
    cols = []
    vals = []

    offsets = [
        (0, 1, 1.0, False),
        (1, 0, 1.0, False),
        (1, 1, 1.41421356237, True),
        (1, -1, 1.41421356237, True),
    ]

    for dy, dx, base_w, diag in offsets:
        y1 = ys + dy
        x1 = xs + dx
        valid = (y1 >= 0) & (y1 < h) & (x1 >= 0) & (x1 < w)
        dst = -np.ones(n, dtype=np.int32)
        if np.any(valid):
            dst[valid] = idx_map[y1[valid], x1[valid]]
        valid = valid & (dst >= 0)

        if diag and np.any(valid):
            y_a = ys + dy
            x_a = xs
            y_b = ys
            x_b = xs + dx
            va = (y_a >= 0) & (y_a < h) & (x_a >= 0) & (x_a < w)
            vb = (y_b >= 0) & (y_b < h) & (x_b >= 0) & (x_b < w)
            inter_a = np.zeros(n, dtype=bool)
            inter_b = np.zeros(n, dtype=bool)
            if np.any(va):
                inter_a[va] = idx_map[y_a[va], x_a[va]] >= 0
            if np.any(vb):
                inter_b[vb] = idx_map[y_b[vb], x_b[vb]] >= 0
            valid = valid & ~(inter_a & inter_b)

        if not np.any(valid):
            continue

        src = np.nonzero(valid)[0]
        dstv = dst[valid]
        dp = 0.5 * (
            prior_dist[ys[src], xs[src]] + prior_dist[ys[dstv], xs[dstv]]
        )
        wgt = base_w * (1.0 + 0.10 * dp / max(1.0, float(ref_length)))
        rows.append(src)
        cols.append(dstv)
        vals.append(wgt)

    if len(rows) == 0:
        return None, None

    row = np.concatenate(rows)
    col = np.concatenate(cols)
    val = np.concatenate(vals)
    graph = csr_matrix((val, (row, col)), shape=(n, n))
    graph = graph + graph.T
    coords = np.stack([xs, ys], axis=1).astype(np.float64)
    return graph, coords


def _graph_candidate(mask, dt, prior, ref_length):
    if skeletonize is None:
        return None, "no_skimage"

    h, w = mask.shape
    skel = skeletonize(mask > 0)
    prior_dist = _prior_distance_image(prior, (h, w))

    roi_radius = max(6.0, 0.35 * float(ref_length))
    skel_roi = skel & (prior_dist <= roi_radius)
    if int(np.count_nonzero(skel_roi)) < 10:
        roi_radius = max(10.0, 0.60 * float(ref_length))
        skel_roi = skel & (prior_dist <= roi_radius)

    graph, coords = _build_skeleton_graph(skel_roi, prior_dist, ref_length)
    if graph is None or coords is None or len(coords) < 2:
        return None, "graph_no_skeleton"

    n = len(coords)
    deg = np.diff(graph.indptr)
    xs = coords[:, 0].astype(np.int32)
    ys = coords[:, 1].astype(np.int32)
    dts = dt[ys, xs]
    boundary_tol = max(3.0, 0.10 * float(ref_length))

    cand = set()

    for t in [prior[0], prior[-1], prior[::-1][0], prior[::-1][-1]]:
        d = np.linalg.norm(coords - t[None, :], axis=1)
        cand.add(int(np.argmin(d)))

    ep = np.nonzero(deg == 1)[0]
    for i in ep:
        if dts[i] <= max(boundary_tol, 3.0):
            cand.add(int(i))

    for t in [prior[0], prior[-1]]:
        d = np.linalg.norm(coords - t[None, :], axis=1)
        valid = (d <= 0.45 * float(ref_length)) & (dts <= max(3.0, boundary_tol))
        idxs = np.nonzero(valid)[0]
        if len(idxs) > 0:
            order = idxs[np.argsort(d[idxs])[:3]]
            for i in order:
                cand.add(int(i))

    if len(cand) < 2:
        for t in [prior[0], prior[-1]]:
            d = np.linalg.norm(coords - t[None, :], axis=1)
            cand.add(int(np.argmin(d)))

    cand = list(cand)
    if len(cand) < 2:
        return None, "graph_not_enough_endpoints"

    if len(cand) > 30:
        scored = []
        for i in cand:
            d0 = min(
                float(np.linalg.norm(coords[i] - prior[0])),
                float(np.linalg.norm(coords[i] - prior[-1])),
            )
            scored.append((float(dts[i]) + 0.15 * d0, i))
        scored.sort(key=lambda z: (z[0], z[1]))
        cand = [i for _, i in scored[:30]]

    cand = sorted(int(i) for i in cand)
    lo = 0.70 * float(ref_length)
    hi = 1.40 * float(ref_length)

    dist_matrix, pred_matrix = dijkstra(
        graph,
        indices=cand,
        directed=False,
        return_predecessors=True,
    )

    best_path = None
    best_q = -1.0
    best_reason = "graph_no_valid_path"

    for si, start in enumerate(cand):
        dist = dist_matrix[si]
        pred = pred_matrix[si]
        for end in cand:
            if end == start:
                continue
            d = dist[end]
            if not np.isfinite(d):
                continue
            if d < 0.4 * lo or d > 1.6 * hi:
                continue

            node_path = [end]
            cur = end
            ok_path = True
            while cur != start:
                nxt = pred[cur]
                if nxt < 0:
                    ok_path = False
                    break
                cur = int(nxt)
                node_path.append(cur)
                if len(node_path) > n + 5:
                    ok_path = False
                    break
            if not ok_path:
                continue

            node_path.reverse()
            pts = coords[node_path]
            if len(pts) < 2:
                continue

            ext = _extend_endpoints(pts, mask, ref_length, max_frac=0.12)
            cand_path = _resample(ext, N_POINTS)
            if cand_path is None:
                continue
            cand_path = _orient_to_prior(cand_path, prior)

            ok, reason, q = _validate_candidate(
                cand_path, mask, dt, prior, ref_length
            )
            if ok:
                if q > best_q + 1e-12:
                    best_q = q
                    best_path = cand_path
            else:
                if best_reason == "graph_no_valid_path":
                    best_reason = "graph_" + reason

    if best_path is None:
        return None, best_reason
    return best_path, "graph"


def recover(mask, prior, ref_length):
    """
    Recover a 50-point equiarc centerline from a cropped foreground mask.

    Parameters
    ----------
    mask : uint8 cropped foreground mask
    prior : (50, 2) local xy prior, already translated by centroid motion
    ref_length : previous reliable length in pixels

    Returns
    -------
    (path_or_None, quality float, method string)
    """
    if mask is None:
        return None, 0.0, "no_mask"

    m = _as_binary_mask(mask)
    if m is None or m.size == 0:
        return None, 0.0, "bad_mask"
    if not np.any(m):
        return None, 0.0, "empty_mask"

    if prior is None:
        return None, 0.0, "bad_prior"
    try:
        prior_arr = np.asarray(prior, dtype=np.float64)
    except Exception:
        return None, 0.0, "bad_prior"
    if prior_arr.shape != (N_POINTS, 2) or not np.all(np.isfinite(prior_arr)):
        return None, 0.0, "bad_prior"

    try:
        rl = float(ref_length)
    except Exception:
        return None, 0.0, "bad_ref_length"
    if not np.isfinite(rl) or rl <= 1.0:
        return None, 0.0, "bad_ref_length"

    working, reason = _main_component(m)
    if working is None:
        return None, 0.0, reason

    dt = cv2.distanceTransform(np.pad(working, 1), cv2.DIST_L2, 5)[1:-1,1:-1]

    best_path = None
    best_q = -1.0
    best_method = ""
    reason_def = "not_run"
    reason_graph = "not_run"

    path_def, reason_def = _deformable_candidate(working, dt, prior_arr, rl)
    if path_def is not None:
        ok, why, q = _validate_candidate(path_def, working, dt, prior_arr, rl)
        if ok:
            best_path = path_def
            best_q = q
            best_method = "temporal"
        else:
            reason_def = why

    path_graph, reason_graph = _graph_candidate(working, dt, prior_arr, rl)
    if path_graph is not None:
        ok, why, q = _validate_candidate(path_graph, working, dt, prior_arr, rl)
        if ok:
            if q > best_q + 1e-12:
                best_path = path_graph
                best_q = q
                best_method = "graph"
            elif abs(q - best_q) <= 1e-12 and best_path is not None:
                pass
        else:
            reason_graph = why

    if best_path is None:
        msg = "def:" + str(reason_def) + ";graph:" + str(reason_graph)
        return None, 0.0, msg

    return best_path, float(best_q), best_method


__all__ = ["recover"]
