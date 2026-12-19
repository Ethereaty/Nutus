import argparse
import json
import math

import cv2
import numpy as np

__all__ = ["detect", "mask_for", "crop_mask", "arenas_to_json"]


def _f(v):
    return float(round(float(v), 6))


def _as_gray_u8(image):
    if image is None:
        raise ValueError("image_8bit_gray is None")
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError("image_8bit_gray must be a 2-D grayscale image")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        mn = float(np.min(arr))
        mx = float(np.max(arr))
        if mx - mn < 1e-6:
            arr = np.zeros(arr.shape, dtype=np.uint8)
        elif 0.0 <= mn and mx <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip((arr - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _find_contours(binary):
    result = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if len(result) == 2:
        return result[0]
    return result[1]


def _extract_contours(gray):
    h, w = gray.shape[:2]
    gray_f = gray.astype(np.float32)
    p1, p99 = np.percentile(gray_f, (1.0, 99.0))
    if p99 > p1 + 1e-6:
        eq = np.clip((gray_f - p1) * (255.0 / (p99 - p1)), 0, 255).astype(np.uint8)
    else:
        eq = gray.copy()

    blur = cv2.GaussianBlur(eq, (5, 5), 0)
    med = float(np.median(blur))
    low = int(max(10, min(210, 0.50 * med)))
    high = int(max(low + 20, min(255, 1.20 * med)))

    edges1 = cv2.Canny(blur, 30, 90, L2gradient=True)
    edges2 = cv2.Canny(blur, low, high, L2gradient=True)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blur)
        edges3 = cv2.Canny(clahe, 40, 120, L2gradient=True)
    except Exception:
        edges3 = edges1

    edges = cv2.bitwise_or(cv2.bitwise_or(edges1, edges2), edges3)

    ksize = int(round(min(h, w) * 0.004))
    if ksize < 3:
        ksize = 3
    if ksize % 2 == 0:
        ksize += 1
    if ksize > 11:
        ksize = 11
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours = list(_find_contours(edges))

    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours.extend(_find_contours(bw))
    contours.extend(_find_contours(cv2.bitwise_not(bw)))
    return contours


def _clip_bbox(minx, miny, maxx, maxy, width, height):
    x0 = int(math.floor(max(0.0, minx)))
    y0 = int(math.floor(max(0.0, miny)))
    x1 = int(math.ceil(min(float(width - 1), maxx)))
    y1 = int(math.ceil(min(float(height - 1), maxy)))
    if x1 < x0:
        x1 = x0
    if y1 < y0:
        y1 = y0
    return [x0, y0, x1, y1]


def _ellipse_vertices(cx, cy, a, b, angle_deg):
    n = 72
    delta = max(1, int(round(360.0 / n)))
    pts = cv2.ellipse2Poly(
        (int(round(cx)), int(round(cy))),
        (max(1, int(round(a))), max(1, int(round(b)))),
        int(round(angle_deg)),
        0,
        360,
        delta,
    )
    pts = np.asarray(pts).reshape(-1, 2)
    return [[float(x), float(y)] for x, y in pts]


def _candidate_from_contour(cnt, height, width, min_area, max_area, border_margin):
    if cnt is None or len(cnt) < 5:
        return None

    area = float(abs(cv2.contourArea(cnt)))
    if area < min_area or area > max_area:
        return None

    x, y, w, h = cv2.boundingRect(cnt)
    if w < 6 or h < 6:
        return None
    if (
        x <= border_margin
        or y <= border_margin
        or (x + w) >= (width - border_margin)
        or (y + h) >= (height - border_margin)
    ):
        return None

    perimeter = float(cv2.arcLength(cnt, True))
    if perimeter <= 0.0:
        return None

    hull = cv2.convexHull(cnt)
    hull_area = float(abs(cv2.contourArea(hull)))
    if hull_area <= 0.0:
        return None

    solidity = area / hull_area
    if solidity < 0.62:
        return None

    points = cnt.reshape(-1, 2).astype(np.float64)

    ellipse_ok = False
    ecx = float(x + w / 2.0)
    ecy = float(y + h / 2.0)
    a = float(w) / 2.0
    b = float(h) / 2.0
    angle = 0.0

    if len(cnt) >= 5:
        try:
            (fx, fy), (ma, mb), ang = cv2.fitEllipse(cnt)
            if ma > 4.0 and mb > 4.0:
                ecx = float(fx)
                ecy = float(fy)
                a = float(ma) / 2.0
                b = float(mb) / 2.0
                angle = float(ang)
                ellipse_ok = True
        except cv2.error:
            pass

    if not ellipse_ok:
        (ccx, ccy), rr = cv2.minEnclosingCircle(cnt)
        if rr > 1.0:
            ecx = float(ccx)
            ecy = float(ccy)
            a = b = float(rr)
            angle = 0.0

    theta = math.radians(angle)
    ct = math.cos(theta)
    st = math.sin(theta)
    dx = points[:, 0] - ecx
    dy = points[:, 1] - ecy
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    norm = np.sqrt((xr / max(a, 1e-6)) ** 2 + (yr / max(b, 1e-6)) ** 2)
    ellipse_res = float(np.mean(np.abs(norm - 1.0)))

    r_c = (a + b) / 2.0
    dist = np.sqrt(dx * dx + dy * dy)
    circle_res = float(np.mean(np.abs(dist - r_c)) / max(r_c, 1e-6))
    aspect = max(a, b) / max(min(a, b), 1e-6)

    eps = max(1.0, 0.02 * perimeter)
    approx = cv2.approxPolyDP(cnt, eps, True)
    nvert = int(len(approx))
    if nvert >= 3:
        poly_area = float(abs(cv2.contourArea(approx)))
        poly_res = float(abs(area - poly_area) / max(area, 1.0))
        poly_convex = bool(cv2.isContourConvex(approx))
    else:
        poly_res = 1.0
        poly_convex = False

    shape = None
    vertices = []
    residual = 1.0

    poly_good = poly_convex and 3 <= nvert <= 10 and poly_res <= 0.065

    if poly_good and (nvert <= 6 or (poly_res + 0.015 < ellipse_res)):
        shape = "polygon"
        vertices = [[float(px), float(py)] for px, py in approx.reshape(-1, 2)]
        residual = poly_res
    elif ellipse_res <= 0.080 and aspect <= 1.25:
        shape = "circle"
        r_c = (a + b) / 2.0
        a = b = r_c
        angle = 0.0
        residual = circle_res
    elif ellipse_res <= 0.110:
        shape = "ellipse"
        residual = ellipse_res
        ang_mod = angle % 180.0
        axis_aligned = min(abs(ang_mod), abs(ang_mod - 90.0), abs(ang_mod - 180.0)) <= 2.0
        if not axis_aligned:
            vertices = _ellipse_vertices(ecx, ecy, a, b, angle)
    elif poly_convex and 3 <= nvert <= 12 and poly_res <= 0.120:
        shape = "polygon"
        vertices = [[float(px), float(py)] for px, py in approx.reshape(-1, 2)]
        residual = poly_res
    else:
        return None

    if shape is None or residual > 0.20:
        return None

    if shape == "polygon":
        if ellipse_ok:
            theta2 = math.radians(angle)
            rx = math.sqrt((a * math.cos(theta2)) ** 2 + (b * math.sin(theta2)) ** 2)
            ry = math.sqrt((a * math.sin(theta2)) ** 2 + (b * math.cos(theta2)) ** 2)
            ellipse_report = [ecx, ecy, rx, ry]
        else:
            pts = np.asarray(vertices, dtype=np.float64)
            minx, maxx = float(pts[:, 0].min()), float(pts[:, 0].max())
            miny, maxy = float(pts[:, 1].min()), float(pts[:, 1].max())
            ellipse_report = [
                (minx + maxx) / 2.0,
                (miny + maxy) / 2.0,
                (maxx - minx) / 2.0,
                (maxy - miny) / 2.0,
            ]
    elif shape == "circle":
        ellipse_report = [ecx, ecy, a, a]
    else:
        theta2 = math.radians(angle)
        rx = math.sqrt((a * math.cos(theta2)) ** 2 + (b * math.sin(theta2)) ** 2)
        ry = math.sqrt((a * math.sin(theta2)) ** 2 + (b * math.cos(theta2)) ** 2)
        ellipse_report = [ecx, ecy, rx, ry]

    if shape == "polygon" or (shape == "ellipse" and vertices):
        pts = np.asarray(vertices, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 3:
            return None
        minx, maxx = float(pts[:, 0].min()), float(pts[:, 0].max())
        miny, maxy = float(pts[:, 1].min()), float(pts[:, 1].max())
    else:
        cx, cy, rx, ry = ellipse_report
        minx, maxx = cx - rx, cx + rx
        miny, maxy = cy - ry, cy + ry

    bbox = _clip_bbox(minx, miny, maxx, maxy, width, height)
    if (
        bbox[0] <= border_margin
        or bbox[1] <= border_margin
        or bbox[2] >= (width - 1 - border_margin)
        or bbox[3] >= (height - 1 - border_margin)
    ):
        return None

    return {
        "shape": shape,
        "ellipse": [
            _f(ellipse_report[0]),
            _f(ellipse_report[1]),
            _f(max(float(ellipse_report[2]), 0.5)),
            _f(max(float(ellipse_report[3]), 0.5)),
        ],
        "vertices": [[_f(px), _f(py)] for px, py in vertices] if vertices else [],
        "fit_residual_fraction": _f(max(0.0, residual)),
        "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
        "area": float(area),
        "cx": float((bbox[0] + bbox[2]) / 2.0),
        "cy": float((bbox[1] + bbox[3]) / 2.0),
        "w": int(bbox[2] - bbox[0] + 1),
        "h": int(bbox[3] - bbox[1] + 1),
        "solidity": float(solidity),
    }


def _relation(a, b):
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 < ix0 or iy1 < iy0:
        return None

    inter = float((ix1 - ix0 + 1) * (iy1 - iy0 + 1))
    area_a = float((ax1 - ax0 + 1) * (ay1 - ay0 + 1))
    area_b = float((bx1 - bx0 + 1) * (by1 - by0 + 1))
    iou = inter / max(1.0, area_a + area_b - inter)
    if iou >= 0.78:
        return "same"

    tol = max(2.0, 0.04 * max(a["w"], a["h"], b["w"], b["h"]))
    a_in_b = (
        ax0 >= bx0 - tol
        and ay0 >= by0 - tol
        and ax1 <= bx1 + tol
        and ay1 <= by1 + tol
    )
    b_in_a = (
        bx0 >= ax0 - tol
        and by0 >= ay0 - tol
        and bx1 <= ax1 + tol
        and by1 <= ay1 + tol
    )
    if not (a_in_b or b_in_a):
        return None

    area_ratio = min(a["area"], b["area"]) / max(a["area"], b["area"], 1.0)
    dx = a["cx"] - b["cx"]
    dy = a["cy"] - b["cy"]
    maxdim = float(max(a["w"], a["h"], b["w"], b["h"]))
    center_close = math.hypot(dx, dy) <= 0.22 * maxdim
    if center_close or area_ratio < 0.15:
        return "same"
    return None


def _best_from_group(group):
    return max(group, key=lambda c: (c["area"], -c["fit_residual_fraction"]))


def _group_candidates(candidates):
    if not candidates:
        return []
    ordered = sorted(
        candidates,
        key=lambda c: (c["area"], -c["fit_residual_fraction"]),
        reverse=True,
    )
    groups = []
    for cand in ordered:
        placed = False
        for group in groups:
            rep = group[0]
            rel = _relation(rep, cand)
            if rel == "same":
                group.append(cand)
                placed = True
                break
        if not placed:
            groups.append([cand])
    return groups


def _parse_shape_hw(shape_hw):
    if isinstance(shape_hw, np.ndarray):
        if shape_hw.ndim < 2:
            raise ValueError("shape_hw array must have at least two dimensions")
        return int(shape_hw.shape[0]), int(shape_hw.shape[1])
    try:
        vals = list(shape_hw)
    except TypeError:
        raise ValueError("shape_hw must be (height,width) or an array")
    if len(vals) < 2:
        raise ValueError("shape_hw must contain at least height and width")
    return int(vals[0]), int(vals[1])


def mask_for(shape_hw, arena):
    height, width = _parse_shape_hw(shape_hw)
    if height <= 0 or width <= 0:
        raise ValueError("shape_hw must have positive height and width")
    if not isinstance(arena, dict):
        raise ValueError("arena must be a dictionary produced by detect()")

    mask = np.zeros((height, width), dtype=np.uint8)
    shape = arena.get("shape")

    if shape == "polygon":
        pts = np.asarray(arena.get("vertices", []), dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3:
            raise ValueError("polygon arena must contain at least three vertices")
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    elif shape == "ellipse" and arena.get("vertices"):
        pts = np.asarray(arena["vertices"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3:
            raise ValueError("rotated ellipse arena vertices are invalid")
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    elif shape in ("circle", "ellipse"):
        ell = arena.get("ellipse")
        if ell is None or len(ell) != 4:
            raise ValueError("circle/ellipse arena must contain ellipse [cx,cy,rx,ry]")
        cx, cy, rx, ry = [float(v) for v in ell]
        rx = max(1.0, rx)
        ry = max(1.0, ry)
        cv2.ellipse(
            mask,
            (int(round(cx)), int(round(cy))),
            (int(round(rx)), int(round(ry))),
            0,
            0,
            360,
            1,
            -1,
        )
    else:
        raise ValueError("arena shape must be one of: circle, ellipse, polygon")

    return mask.astype(bool)


def crop_mask(shape_hw, arena):
    mask = mask_for(shape_hw, arena)
    bbox = arena.get("bbox")
    if bbox is None or len(bbox) != 4:
        raise ValueError("arena must contain bbox [x0,y0,x1,y1]")
    x0, y0, x1, y1 = [int(v) for v in bbox]
    height, width = mask.shape[:2]
    x0 = max(0, min(x0, width - 1))
    x1 = max(0, min(x1, width - 1))
    y0 = max(0, min(y0, height - 1))
    y1 = max(0, min(y1, height - 1))
    if x1 < x0 or y1 < y0:
        raise ValueError("arena bbox is invalid")
    return mask[y0 : y1 + 1, x0 : x1 + 1]


def _check_overlaps(candidates, shape_hw):
    if len(candidates) < 2:
        return

    masks = []
    areas = []
    for cand in candidates:
        m = mask_for(shape_hw, cand)
        masks.append(m)
        areas.append(int(m.sum()))

    for i in range(len(candidates)):
        if areas[i] == 0:
            continue
        for j in range(i + 1, len(candidates)):
            if areas[j] == 0:
                continue
            inter = int(np.logical_and(masks[i], masks[j]).sum())
            if inter <= 0:
                continue
            min_area = min(areas[i], areas[j])
            if inter > 0.12 * min_area:
                raise ValueError(
                    "Unsafe overlapping arena hypotheses: detected arena masks overlap "
                    "significantly. Check for merged/overlapping wells or adjust the "
                    "representative frame, expected count, or detection settings."
                )


def _sort_candidates(candidates, shape_hw):
    height, width = shape_hw
    if not candidates:
        return []

    row_tol = max(12.0, min(height, width) * 0.05)
    items = []
    for cand in candidates:
        items.append((cand, float(cand["cx"]), float(cand["cy"])))

    rows = []
    for item in sorted(items, key=lambda t: (t[2], t[1])):
        _, _, cy = item
        placed = False
        for row in rows:
            mean_cy = sum(t[2] for t in row) / len(row)
            if abs(cy - mean_cy) <= row_tol:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    rows.sort(key=lambda row: sum(t[2] for t in row) / len(row))
    ordered = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        ordered.extend(t[0] for t in row)
    return ordered


def _arena_output(candidate, arena_id):
    return {
        "id": str(arena_id),
        "shape": candidate["shape"],
        "ellipse": [float(v) for v in candidate["ellipse"]],
        "vertices": [[float(x), float(y)] for x, y in candidate["vertices"]],
        "fit_residual_fraction": float(candidate["fit_residual_fraction"]),
        "bbox": [int(v) for v in candidate["bbox"]],
    }


def detect(image_8bit_gray, expected=None):
    gray = _as_gray_u8(image_8bit_gray)
    height, width = gray.shape[:2]
    if height < 16 or width < 16:
        raise ValueError("image is too small for arena detection")

    if expected is not None:
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            raise ValueError("expected must be a positive integer or None")

    image_area = float(height * width)
    if expected is not None:
        min_area = max(64.0, min(image_area * 0.001, image_area / (expected * 200.0)))
    else:
        min_area = max(64.0, image_area * 0.001)
    max_area = image_area * 0.95
    border_margin = max(2, int(round(min(height, width) * 0.003)))

    contours = _extract_contours(gray)
    candidates = []
    for cnt in contours:
        cand = _candidate_from_contour(
            cnt,
            height,
            width,
            min_area,
            max_area,
            border_margin,
        )
        if cand is not None:
            candidates.append(cand)

    if not candidates:
        raise ValueError(
            "No plausible arena shapes detected. Use a representative overhead "
            "blank/opening frame with sufficient contrast and verify that arenas "
            "are fully inside the image border."
        )

    groups = _group_candidates(candidates)
    reps = [_best_from_group(group) for group in groups]
    if not reps:
        raise ValueError("No arena representatives remained after grouping.")

    max_rep_area = max(c["area"] for c in reps)
    reps = [c for c in reps if c["area"] >= max_rep_area * 0.05]
    if not reps:
        raise ValueError("No arenas remained after tiny-object filtering.")

    _check_overlaps(reps, (height, width))
    reps = _sort_candidates(reps, (height, width))

    arenas = []
    for idx, cand in enumerate(reps, start=1):
        arenas.append(_arena_output(cand, f"arena_{idx:02d}"))

    if expected is not None and len(arenas) != expected:
        raise ValueError(
            f"Detected {len(arenas)} arena(s) but expected {expected}. "
            "Use a cleaner representative frame, adjust framing so arenas are "
            "fully inside the image, or verify the expected count."
        )

    if not arenas:
        raise ValueError("No arenas detected after filtering.")

    return arenas


def arenas_to_json(arenas):
    return json.dumps(arenas, separators=(",", ":"), sort_keys=False)


def _main():
    parser = argparse.ArgumentParser(
        description="Detect arenas in a representative overhead 8-bit gray frame."
    )
    parser.add_argument("image", help="path to the representative gray image")
    parser.add_argument("--expected", type=int, default=None, help="expected total number of arenas")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation")
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    try:
        arenas = detect(img, expected=args.expected)
    except ValueError as exc:
        raise SystemExit(f"arena detection failed: {exc}")

    print(json.dumps(arenas, indent=args.indent, sort_keys=False))


if __name__ == "__main__":
    _main()
