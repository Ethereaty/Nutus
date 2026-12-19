"""First-frame rim validation for reusing confirmed arena geometry."""
from __future__ import annotations

import math

import cv2
import numpy as np

__all__ = ["validate_reuse"]

_CENTER_MIN_PX = 20.0
_SIZE_MIN_PX = 20.0
_REUSE_FRACTION = 0.02
_EVIDENCE_FRACTION = 0.25
_EVIDENCE_MIN = 12
_MAX_CONDITION = 1.0e7
_MIN_SCALE = 0.5
_MAX_SCALE = 2.0


def _reject(aid, message):
    raise ValueError(f"Arena {aid}: {message} Confirm this recording again.")


def _shape_center_and_radii(arena):
    aid = arena.get("id", "?")
    shape = arena.get("shape")
    if shape in ("circle", "ellipse") and not arena.get("vertices"):
        ell = arena.get("ellipse")
        if not isinstance(ell, (list, tuple)) or len(ell) != 4:
            _reject(aid, "confirmed ellipse geometry is invalid.")
        try:
            cx, cy, rx, ry = (float(v) for v in ell)
        except (TypeError, ValueError):
            _reject(aid, "confirmed ellipse geometry is invalid.")
        if not all(math.isfinite(v) for v in (cx, cy, rx, ry)) or rx <= 0.0 or ry <= 0.0:
            _reject(aid, "confirmed ellipse geometry is invalid.")
        return np.array([cx, cy], dtype=np.float64), float(rx), float(ry)
    if shape == "polygon" or (shape == "ellipse" and arena.get("vertices")):
        verts = np.asarray(arena.get("vertices"), dtype=np.float64)
        if (verts.ndim != 2 or verts.shape[1] != 2 or len(verts) < 3
                or not np.isfinite(verts).all()):
            _reject(aid, "confirmed polygon geometry is invalid.")
        if len(verts) > 3 and np.allclose(verts[0], verts[-1]):
            verts = verts[:-1]
        if len(verts) < 3:
            _reject(aid, "confirmed polygon geometry is invalid.")
        low, high = verts.min(axis=0), verts.max(axis=0)
        center = (low + high) / 2.0
        rx = max(float((high[0] - low[0]) / 2.0), 0.5)
        ry = max(float((high[1] - low[1]) / 2.0), 0.5)
        return center, rx, ry
    _reject(aid, f"shape {shape!r} is not supported for reuse.")


def _ellipse_samples(center, rx, ry):
    n = int(max(180, min(720, round(2.0 * math.pi * max(rx, ry) / 4.0))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    c = np.cos(t)
    s = np.sin(t)
    points = np.column_stack([center[0] + rx * c, center[1] + ry * s])
    gx = c / rx
    gy = s / ry
    norm = np.hypot(gx, gy)
    normals = np.column_stack([gx / norm, gy / norm])
    return points, normals


def _polygon_samples(vertices):
    pts = np.asarray(vertices, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("invalid polygon vertices")
    if len(pts) > 3 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("invalid polygon vertices")
    centroid = pts.mean(axis=0)
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    perimeter = float(lengths.sum())
    if not math.isfinite(perimeter) or perimeter <= 0.0:
        raise ValueError("invalid polygon vertices")
    total = int(max(180, min(720, round(perimeter / 4.0))))
    points = []
    normals = []
    for i, vec in enumerate(edges):
        length = float(lengths[i])
        if length <= 1.0e-9:
            continue
        a = pts[i]
        count = max(2, int(round(total * length / perimeter)))
        normal = np.array([-vec[1], vec[0]], dtype=np.float64) / length
        mid = a + vec * 0.5
        if float(np.dot(normal, mid - centroid)) < 0.0:
            normal = -normal
        for j in range(count):
            t = (j + 0.5) / count
            points.append(a + vec * t)
            normals.append(normal)
    if len(points) < _EVIDENCE_MIN:
        raise ValueError("invalid polygon vertices")
    return np.asarray(points, dtype=np.float64), np.asarray(normals, dtype=np.float64)


def _boundary_samples(arena):
    aid = arena.get("id", "?")
    center, rx, ry = _shape_center_and_radii(arena)
    shape = arena.get("shape")
    if shape in ("circle", "ellipse") and not arena.get("vertices"):
        points, normals = _ellipse_samples(center, rx, ry)
    else:
        try:
            points, normals = _polygon_samples(arena.get("vertices"))
        except ValueError:
            _reject(aid, "confirmed polygon geometry is invalid.")
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        _reject(aid, "confirmed geometry is invalid.")
    return points, normals, center, rx, ry


def _as_gray(image):
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError("First-frame image must be a 2-D grayscale array.")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("First-frame image must be numeric.")
    return arr.astype(np.float32, copy=False)


def _gradient_magnitude(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _validate_one(image, arena):
    aid = arena.get("id", "?")
    points, normals, center, rx, ry = _boundary_samples(arena)
    radius = max(float(rx), float(ry))
    center_tol = max(_CENTER_MIN_PX, _REUSE_FRACTION * radius)
    size_tol_x = max(_SIZE_MIN_PX, _REUSE_FRACTION * float(rx))
    size_tol_y = max(_SIZE_MIN_PX, _REUSE_FRACTION * float(ry))
    search = float(max(24.0, 1.5 * max(center_tol, size_tol_x, size_tol_y)))

    x0 = int(math.floor(float(points[:, 0].min()) - search - 4.0))
    x1 = int(math.ceil(float(points[:, 0].max()) + search + 4.0))
    y0 = int(math.floor(float(points[:, 1].min()) - search - 4.0))
    y1 = int(math.ceil(float(points[:, 1].max()) + search + 4.0))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image.shape[1], x1)
    y1 = min(image.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        _reject(aid, "the confirmed boundary is outside the first frame.")
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        _reject(aid, "the confirmed boundary is outside the first frame.")
    mag = _gradient_magnitude(crop)
    if not np.isfinite(mag).all():
        _reject(aid, "the first-frame rim evidence is not finite.")
    offsets = np.arange(-math.ceil(search), math.ceil(search) + 1, 1.0, dtype=np.float64)
    best_values = np.empty(len(points), dtype=np.float64)
    best_offsets = np.empty(len(points), dtype=np.float64)
    at_limit = 0
    for i in range(len(points)):
        p = points[i]
        n = normals[i]
        xs = p[0] + n[0] * offsets - x0
        ys = p[1] + n[1] * offsets - y0
        ix = np.rint(xs).astype(np.int64)
        iy = np.rint(ys).astype(np.int64)
        valid = (ix >= 0) & (ix < crop.shape[1]) & (iy >= 0) & (iy < crop.shape[0])
        if not valid.any():
            best_values[i] = 0.0
            best_offsets[i] = 0.0
            continue
        vals = mag[iy[valid], ix[valid]]
        k = int(np.argmax(vals))
        best_values[i] = float(vals[k])
        best_offsets[i] = float(offsets[valid][k])
        if abs(best_offsets[i]) >= search - 0.5:
            at_limit += 1

    cut = max(20.0, 0.20 * float(np.percentile(best_values, 90.0)))
    strong = best_values >= cut
    strong_count = int(np.count_nonzero(strong))
    min_strong = max(_EVIDENCE_MIN, int(math.ceil(_EVIDENCE_FRACTION * len(points))))
    if strong_count < min_strong:
        _reject(aid, f"rim evidence is insufficient ({strong_count}/{len(points)} samples).")
    if at_limit > 0.50 * len(points):
        _reject(aid, "rim evidence sits at the local search limit.")
    use = strong
    if int(np.count_nonzero(use)) < 3:
        _reject(aid, "rim evidence is insufficient for a stable fit.")

    radial = (points[use]-center)*normals[use]
    A = np.column_stack([normals[use], radial])
    b = best_offsets[use]
    try:
        solution, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        _reject(aid, "rim evidence could not be fitted safely.")
    if rank < 4 or not np.isfinite(solution).all():
        _reject(aid, "rim evidence is underdetermined.")
    condition = float(np.linalg.cond(A))
    if not math.isfinite(condition) or condition > _MAX_CONDITION:
        _reject(aid, "rim evidence is underdetermined or inconsistent.")

    residual = b - A @ solution
    median_residual = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_residual)))
    robust_sigma = 1.4826 * mad
    keep = np.abs(residual - median_residual) <= max(3.0, 3.0 * robust_sigma)
    min_inliers = max(_EVIDENCE_MIN, int(math.ceil(0.60 * len(b))))
    if int(np.count_nonzero(keep)) < min_inliers:
        _reject(aid, "rim evidence is too inconsistent for reuse.")

    A = A[keep]
    b = b[keep]
    try:
        solution, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        _reject(aid, "rim evidence could not be fitted safely.")
    if rank < 4 or not np.isfinite(solution).all():
        _reject(aid, "rim evidence is underdetermined.")
    condition = float(np.linalg.cond(A))
    if not math.isfinite(condition) or condition > _MAX_CONDITION:
        _reject(aid, "rim evidence is underdetermined or inconsistent.")

    predicted = A @ solution
    rms = float(np.sqrt(np.mean((b - predicted) ** 2)))
    tx, ty, delta_x, delta_y = (float(v) for v in solution)
    scales = (1.0+delta_x, 1.0+delta_y)
    if not all(_MIN_SCALE <= value <= _MAX_SCALE for value in scales):
        _reject(aid, "estimated size change is not plausible.")
    center_shift = math.hypot(tx, ty)
    size_delta_x = abs(delta_x)*float(rx)
    size_delta_y = abs(delta_y)*float(ry)
    residual_tol = max(10.0, 0.5 * max(center_tol, size_tol_x, size_tol_y))
    if not math.isfinite(rms) or rms > residual_tol:
        _reject(aid, f"rim evidence is inconsistent (fit residual {rms:.1f} px).")
    if center_shift > center_tol:
        _reject(aid, f"first-frame center differs by {center_shift:.1f} px (limit {center_tol:.1f} px).")
    if size_delta_x > size_tol_x or size_delta_y > size_tol_y:
        _reject(aid, f"first-frame size differs by {size_delta_x:.1f}x{size_delta_y:.1f} px (limit {size_tol_x:.1f}x{size_tol_y:.1f} px).")

    inlier_count = int(len(b))
    if inlier_count < max(_EVIDENCE_MIN, int(math.ceil(0.20 * len(points)))):
        _reject(aid, "rim evidence is insufficient after outlier rejection.")

    return {
        "id": str(aid),
        "center_shift_px": center_shift,
        "size_delta_px": [size_delta_x, size_delta_y],
        "scale": list(scales),
        "rim_samples": int(len(points)),
        "rim_strong_samples": strong_count,
        "rim_inlier_samples": inlier_count,
        "residual_rms_px": rms,
        "center_tolerance_px": center_tol,
        "size_tolerance_px": [size_tol_x, size_tol_y],
    }


def validate_reuse(first_frame, arenas):
    image = _as_gray(first_frame)
    if not isinstance(arenas, (list, tuple)) or not arenas:
        raise ValueError("No confirmed arenas to validate for reuse.")
    return [_validate_one(image, arena) for arena in arenas]
