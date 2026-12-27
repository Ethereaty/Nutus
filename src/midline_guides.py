"""Midlines from paired sides of one silhouette and explicit H-to-T guide curves.

All points refer to pixel indices. The helpers take crop-local coordinates.
No routine here decides which end is the head.
"""

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _sample(path, n=50):
    arc = _arc(path)
    t = np.linspace(0, arc[-1], n)
    return np.column_stack([np.interp(t, arc, v) for v in path.T])


def _inside(p, mask):
    xy = np.rint(p).astype(int)
    return bool(
        (xy >= 0).all()
        and (xy < mask.shape[::-1]).all()
        and mask[xy[:, 1], xy[:, 0]].all()
    )


def _valid(path, mask):
    if not np.isfinite(path).all() or not _inside(path, mask):
        return False
    seg = np.diff(path, axis=0)
    dist = np.linalg.norm(seg, axis=1)
    if min(dist) < 1e-6:
        return False
    n = max(2, int(np.ceil(max(dist) * 2)) + 1)
    if not _inside(np.linspace(path[:-1], path[1:], n).reshape(-1, 2), mask):
        return False
    a, b = path[:-1], path[1:]
    i, j = np.triu_indices(len(a), 2)

    def side(i, x):
        d = x - a[i]
        return seg[i, 0] * d[:, 1] - seg[i, 1] * d[:, 0]

    overlap = (
        np.minimum(np.maximum(a[i], b[i]), np.maximum(a[j], b[j]))
        >= np.maximum(np.minimum(a[i], b[i]), np.minimum(a[j], b[j]))
    ).all(1)
    return not (
        overlap
        & (side(i, a[j]) * side(i, b[j]) <= 0)
        & (side(j, a[i]) * side(j, b[i]) <= 0)
    ).any()


def _interpolate(nodes):
    """Allocate 49 segments in proportion to arc length, keeping every click exact."""
    t = _arc(nodes)
    if np.any(np.diff(t) < 0.5) or len(t) > 50:
        return None
    counts = np.ones(len(t) - 1, int)
    for _ in range(50 - len(t)):
        counts[np.argmax(np.diff(t) / counts)] += 1
    idx = np.r_[0, np.cumsum(counts)]
    target = np.interp(np.arange(50), idx, t)
    curve = PchipInterpolator(t, nodes)(target)
    curve[idx] = nodes
    return curve


def _paired_sides(mask, tips):
    # Ordered boundary correspondence. Match across the body, not along its
    # interior. Unequal steps allow the outside of a turn to be longer.
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if len(contours) != 1:
        return None
    ring = contours[0].reshape(-1, 2).astype(float)
    a, b = np.linalg.norm(ring[:, None] - tips, axis=2).argmin(0)
    if min(abs(b - a), len(ring) - abs(b - a)) < 5:
        return None
    n = 73

    def side(sign):
        length = ((b - a) * sign) % len(ring)
        chain = ring[(a + sign * np.arange(length + 1)) % len(ring)]
        return _sample(chain, n)

    left, right = side(1), side(-1)
    # Penalize stretched or diagonal chords. A section crossing background
    # cannot provide a useful midpoint in a bent or folded animal.
    diff = left[:, None] - right
    typical = max(2.0, 2 * mask.sum() / len(ring))
    cost = (diff**2).sum(-1) / typical**2
    for t in np.linspace(0.08, 0.92, 11):
        x, y = np.rint(right + t * diff).astype(int).transpose(2, 0, 1)
        cost[mask[y, x] == 0] = np.inf
    d = np.arange(n)
    cost += 2 * ((d[:, None] - d) / n) ** 2
    score = np.full((n + 1, n + 1), np.inf)
    step = np.zeros((n, n), np.uint8)
    score[0, 0] = 0
    for k in range(2 * n - 1):
        i = np.arange(max(0, k - n + 1), min(k + 1, n))
        j = k - i
        candidates = np.stack(
            (score[i, j], score[i + 1, j] + 0.12, score[i, j + 1] + 0.12)
        )
        step[i, j] = candidates.argmin(0)
        score[i + 1, j + 1] = cost[i, j] + candidates.min(0)
    if not np.isfinite(score[-1, -1]):
        return None
    i = j = n - 1
    links = []
    while i >= 0 and j >= 0:
        links.append((left[i], right[j]))
        move = step[i, j]
        i -= int(move != 1)
        j -= int(move != 2)
    return np.array(links[::-1])


def _sections(path, mask):
    """From each station take the first exit on each side along the local normal."""
    smooth = gaussian_filter1d(path, 1.6, axis=0, mode="nearest")
    tangent = np.gradient(smooth, axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1)[:, None])
    extent = min(
        np.hypot(*mask.shape), max(8.0, 3 * mask.sum() / max(1, _arc(path)[-1]))
    )
    radii = np.arange(0.25, extent + 0.5, 0.5)
    samples = (
        path[:, None, None]
        + normal[:, None, None]
        * np.array([-1, 1])[None, :, None, None]
        * radii[None, None, :, None]
    )
    x, y = np.rint(samples).astype(int).transpose(3, 0, 1, 2)
    h, w = mask.shape
    on = (
        (x >= 0)
        & (y >= 0)
        & (x < w)
        & (y < h)
        & (mask[y.clip(0, h - 1), x.clip(0, w - 1)] != 0)
    )
    width = (~on).argmax(2) * 0.5
    links = (
        path[:, None]
        + normal[:, None] * np.array([-1, 1])[None, :, None] * width[:, :, None]
    )
    ok = (~on).any(2).all(1) & (width.sum(1) >= 2)
    ok[:3] = False
    ok[-3:] = False
    return links, ok


def fit(mask, points, *, controls=None, prior=None):
    """Return a 50-point curve, its method/status and diagnostic sections."""
    pts = np.asarray(points, dtype=float)
    if not _inside(pts, mask):
        return None, "outside_mask", []
    if controls is not None:
        nodes = np.vstack([pts[0], controls, pts[1]])
        if not _inside(nodes, mask):
            return None, "guide_outside", []
        curve = _interpolate(nodes)
        if curve is None or not _valid(curve, mask):
            return None, "guide_invalid", []
        method = "manual_curve"
    else:
        if tuple(pts[0]) > tuple(pts[1]):
            p, how, sections = fit(
                mask, pts[::-1], prior=None if prior is None else prior[::-1]
            )
            return (p[::-1] if p is not None else None), how, sections[::-1]
        links = _paired_sides(mask, pts)
        if links is None:
            return None, "ambiguous_sides", []
        mid = links.mean(1)
        mid[[0, -1]] = pts
        curve = _sample(gaussian_filter1d(mid, 1.2, axis=0, mode="nearest"))
        curve[[0, -1]] = pts
        method = "section_midpoints"
        if prior is not None:
            method = "guided_sections"
            prior = _sample(np.asarray(prior, dtype=float))
            if np.linalg.norm(curve - prior, axis=1).mean() > 0.22 * _arc(prior)[-1]:
                return None, "shape_conflict", []
            curve = 0.75 * prior + 0.25 * curve
        # Regularize curvature while keeping both annotated tips fixed. Taper
        # the influence of long oblique sections near the two end caps.
        d2 = np.diff(np.eye(50), 2, axis=0)
        weights = (
            np.minimum(1.0, np.minimum(np.arange(50), np.arange(49, -1, -1)) / 5) ** 2
        )
        K = np.diag(weights) + 6 * (d2.T @ d2)
        for _ in range(5):
            cuts, ok = _sections(curve, mask)
            if ok.sum() < 25:
                return None, "ambiguous_sides", []
            updated = curve.copy()
            updated[ok] = 0.45 * curve[ok] + 0.55 * cuts[ok].mean(1)
            if prior is not None:
                updated = 0.42 * updated + 0.58 * prior
            rhs = weights[:, None] * updated
            updated[1:-1] = np.linalg.solve(
                K[1:-1, 1:-1], rhs[1:-1] - K[1:-1][:, [0, -1]] @ pts
            )
            updated[[0, -1]] = pts
            curve = _sample(updated)
        curve[[0, -1]] = pts
        if not _valid(curve, mask):
            return None, "no_route", []
    cuts, ok = _sections(curve, mask)
    return curve, method, cuts[ok][::3]


def transfer(axis, old, new):
    """Advect the whole curve between two registered crops using mask distance fields."""
    if (
        min(old.sum(), new.sum()) < 1
        or min(old.sum(), new.sum()) / max(old.sum(), new.sum()) < 0.65
    ):
        return None
    pad = 18
    h, w = np.maximum(old.shape, new.shape) + pad * 2

    def field(mask):
        binary = np.zeros((h, w), np.uint8)
        binary[pad : pad + mask.shape[0], pad : pad + mask.shape[1]] = mask
        signed = cv2.distanceTransform(binary, cv2.DIST_L2, 5) - cv2.distanceTransform(
            1 - binary, cv2.DIST_L2, 5
        )
        size = max(4.0, float(signed.max()))
        return np.clip(127 + 105 * signed / size, 0, 255).astype(np.uint8)

    a, b = field(old), field(new)
    xy = np.ascontiguousarray(axis + pad, dtype=np.float32).reshape(-1, 1, 2)
    opts = dict(winSize=(21, 21), maxLevel=2)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, xy, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **opts)
    reliable = (
        (ok.reshape(-1) > 0)
        & (valid.reshape(-1) > 0)
        & (np.linalg.norm((back - xy).reshape(-1, 2), axis=1) < 2.0)
    )
    if reliable.sum() < 8:
        return None
    motion = (nxt - xy).reshape(-1, 2)
    t = np.arange(len(axis))
    shifts = np.column_stack([np.interp(t, t[reliable], v[reliable]) for v in motion.T])
    moved = axis + gaussian_filter1d(shifts, 1.8, axis=0, mode="nearest")
    if np.max(np.linalg.norm(moved - axis, axis=1)) > 0.3 * _arc(axis)[-1]:
        return None
    return moved


def propagate(result, keys, guides, image, assign, breaks, times, radius, direction):
    """Carry a full guide through changing masks, independently of raw axis ordering."""
    proposals = {}
    visited = set()
    moves = {"both": (-1, 1), "forward": (1,), "backward": (-1,)}[direction]
    for i, control in sorted(guides.items()):
        mask, origin = image(i)
        if mask is None:
            raise ValueError(f"Frame {i} has no usable mask. Keep the tips only.")
        base, method, cuts = fit(
            mask, np.array(keys[i]) - origin, controls=control - origin
        )
        if base is None:
            raise ValueError(
                f"Frame {i}: draw a non-crossing guide inside the outline. Add points at the bends."
            )
        assign(result[i], base, method, cuts, origin)
        for step in moves:
            path, old, offset = base, mask, origin
            for distance in range(1, radius + 1):
                j = i + step * distance
                if not 0 <= j < len(result) or j in keys:
                    break
                visited.add(j)
                if max(j, j - step) in breaks or result[j]["status"] == "conflict":
                    break
                next_mask, next_origin = image(j)
                if next_mask is None:
                    break
                span = _arc(path)[-1]
                if np.linalg.norm(next_origin - offset) > 0.40 * span:
                    break
                prior = transfer(path, old, next_mask)
                if prior is None:
                    break
                ends = prior[[0, -1]].copy()
                for k, pt in enumerate(ends):
                    if not _inside(pt[None], next_mask):
                        y, x = np.nonzero(next_mask)
                        d = (x - pt[0]) ** 2 + (y - pt[1]) ** 2
                        nearest = d.argmin()
                        if d[nearest] <= max(2.0, span * 0.035) ** 2:
                            ends[k] = [x[nearest], y[nearest]]
                if not _inside(ends, next_mask):
                    break
                fitted, how, sections = fit(next_mask, ends, prior=prior)
                if fitted is None:
                    break
                if not 0.70 <= _arc(fitted)[-1] / span <= 1.35:
                    break
                proposals.setdefault(j, []).append((i, fitted, sections))
                # Do not feed the smoothed section fit back into the flow:
                # repeated filtering shortens a bend even under rigid motion.
                prior[[0, -1]] = ends
                path, old, offset = prior, next_mask, next_origin
    # The first failing observation is a barrier. Do not quietly resume with
    # endpoint-only proposals from the same guide beyond it.
    for j, item in enumerate(result):
        if j in keys or item["status"] == "conflict":
            continue
        if j not in proposals:
            if j in visited or any(a in guides for a in item["anchors"]):
                item.update(
                    points=None,
                    head_index=None,
                    status="review" if j in visited else "unmarked",
                )
            continue
        mask, origin = image(j)
        left, path, cuts = proposals[j][0]
        sources = [left]
        if len(proposals[j]) == 2:
            right, other, _ = proposals[j][1]
            sources.append(right)
            if np.linalg.norm(path - other, axis=1).mean() > 0.13 * _arc(path)[-1]:
                item.update(
                    status="conflict", points=None, head_index=None, anchors=sources
                )
                continue
            w = (times[j] - times[left]) / (times[right] - times[left])
            prior = (1 - w) * path + w * other
            path, how, cuts = fit(mask, prior[[0, -1]], prior=prior)
            if path is None:
                item.update(
                    status="review", points=None, head_index=None, anchors=sources
                )
                continue
        item.update(
            status="suggested",
            points=(path[[0, -1]] + origin).tolist(),
            head_index=None,
            anchors=sources,
        )
        assign(item, path, "guided_sections", cuts, origin)
