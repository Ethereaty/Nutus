import math

import numpy as np
import cv2

__all__ = ["estimate_background", "body_lengths", "centroid"]


def _to_grayscale(arr):
    """Return a 2-D grayscale view/copy for common gray/BGR/BGRA inputs."""
    a = np.asarray(arr)
    if a.ndim == 3:
        if a.shape[2] == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        elif a.shape[2] == 4:
            a = cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY)
        else:
            a = a[:, :, 0]
    return a


def _gray_crop(frame, x0, y0, x1, y1):
    crop = np.asarray(frame)[y0:y1, x0:x1]
    if crop.ndim == 3:
        if crop.shape[2] == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        elif crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
        else:
            crop = crop[:, :, 0]
    return crop


def _erode_mask(mask, margin):
    m = (np.asarray(mask).astype(np.uint8) > 0).astype(np.uint8)
    if margin <= 0:
        return m.astype(bool)
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(m, kernel, iterations=int(margin))
    return eroded.astype(bool)


def _get_arena_bbox(arena, shape):
    """
    Best-effort arena bbox extraction.

    Accepted arena forms include:
      - {'bbox': (x0, y0, x1, y1)}
      - {'x0': ..., 'y0': ..., 'x1': ..., 'y1': ...}
      - {'mask': full_resolution_mask}
      - {'center': (cx, cy), 'radius': r}
      - {'polygon': Nx2 array}
      - (x0, y0, x1, y1)

    The returned bbox is half-open: x0 <= x < x1, y0 <= y < y1.
    No metadata scaling is applied.
    """
    H, W = shape[:2]
    x0, y0, x1, y1 = 0, 0, W, H

    if isinstance(arena, dict):
        if arena.get("bbox") is not None:
            bb = arena["bbox"]
            if isinstance(bb, dict):
                x0 = bb.get("x0", bb.get("x", bb.get("left", 0)))
                y0 = bb.get("y0", bb.get("y", bb.get("top", 0)))
                x1 = bb.get("x1", bb.get("right", W))
                y1 = bb.get("y1", bb.get("bottom", H))
            else:
                arr = np.asarray(bb).ravel()
                if arr.size >= 4:
                    x0, y0, x1, y1 = arr[:4]
        elif all(k in arena for k in ("x0", "y0", "x1", "y1")):
            x0 = arena["x0"]
            y0 = arena["y0"]
            x1 = arena["x1"]
            y1 = arena["y1"]
        elif arena.get("mask") is not None:
            m = np.asarray(arena["mask"])
            if m.ndim == 2 and m.shape == (H, W):
                ys, xs = np.nonzero(m)
                if xs.size > 0:
                    x0 = xs.min()
                    x1 = xs.max() + 1
                    y0 = ys.min()
                    y1 = ys.max() + 1
        elif "center" in arena and ("radius" in arena or "r" in arena):
            c = arena["center"]
            if isinstance(c, dict):
                cx = c.get("x", 0)
                cy = c.get("y", 0)
            else:
                cx, cy = c[0], c[1]
            r = arena.get("radius", arena.get("r", min(H, W) // 4))
            x0 = cx - r
            x1 = cx + r
            y0 = cy - r
            y1 = cy + r
        elif "polygon" in arena:
            poly = np.asarray(arena["polygon"])
            if poly.ndim == 2 and poly.shape[1] >= 2:
                x0 = np.min(poly[:, 0])
                x1 = np.max(poly[:, 0]) + 1
                y0 = np.min(poly[:, 1])
                y1 = np.max(poly[:, 1]) + 1
    elif isinstance(arena, (list, tuple, np.ndarray)):
        arr = np.asarray(arena).ravel()
        if arr.size >= 4:
            x0, y0, x1, y1 = arr[:4]

    x0 = int(np.floor(float(x0)))
    y0 = int(np.floor(float(y0)))
    x1 = int(np.ceil(float(x1)))
    y1 = int(np.ceil(float(y1)))

    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1

    x0 = max(0, min(W, x0))
    x1 = max(0, min(W, x1))
    y0 = max(0, min(H, y0))
    y1 = max(0, min(H, y1))

    if x1 <= x0:
        x1 = min(W, x0 + 1)
    if y1 <= y0:
        y1 = min(H, y0 + 1)

    return x0, y0, x1, y1


def _resolve_arena_mask(mask_for_function, arena, shape, bbox):
    """
    Resolve a boolean arena mask for a bbox crop.

    mask_for_function is tried with several common signatures.  It may return a
    full-resolution mask or a crop-sized mask.  If no mask can be resolved, the
    bbox interior is returned as valid.
    """
    H, W = shape[:2]
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    w = x1 - x0
    crop_shape = (h, w)

    if isinstance(arena, dict) and arena.get("mask") is not None:
        m = np.asarray(arena["mask"])
        if m.shape == (H, W):
            return m[y0:y1, x0:x1].astype(bool)
        if m.shape == crop_shape:
            return m.astype(bool)

    if callable(mask_for_function):
        attempts = [
            (arena, (H, W)),
            (arena, crop_shape),
            (arena,),
            ((H, W),),
            (crop_shape,),
            (arena, bbox),
        ]
        for args in attempts:
            try:
                m = mask_for_function(*args)
            except TypeError:
                continue
            except Exception:
                continue
            if m is None:
                continue
            m = np.asarray(m)
            if m.shape == (H, W):
                return m[y0:y1, x0:x1].astype(bool)
            if m.shape == crop_shape:
                return m.astype(bool)

    if isinstance(arena, dict) and "polygon" in arena:
        poly = np.asarray(arena["polygon"], dtype=np.int32)
        if poly.ndim == 2 and poly.shape[1] >= 2:
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(m, [poly], 1)
            return m[y0:y1, x0:x1].astype(bool)

    if isinstance(arena, dict) and "center" in arena:
        c = arena["center"]
        if isinstance(c, dict):
            cx = c.get("x", 0)
            cy = c.get("y", 0)
        else:
            cx, cy = c[0], c[1]
        r = arena.get("radius", arena.get("r", None))
        if r is not None:
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(m, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
            return m[y0:y1, x0:x1].astype(bool)

    return np.ones((h, w), dtype=bool)


def _temporal_median_crop(samples, x0, y0, x1, y1, max_pixels=2_000_000):
    """Chunked temporal median for one crop, bounded by max_pixels per stack."""
    h = y1 - y0
    w = x1 - x0
    n = len(samples)
    out = np.empty((h, w), dtype=np.float32)

    if h <= 0 or w <= 0 or n <= 0:
        return out

    if h * w * n <= max_pixels:
        stack = np.empty((n, h, w), dtype=np.float32)
        for i, frame in enumerate(samples):
            stack[i] = _gray_crop(frame, x0, y0, x1, y1).astype(np.float32)
        out[:] = np.median(stack, axis=0).astype(np.float32)
    else:
        rows_per_chunk = max(1, int(max_pixels // max(1, w * n)))
        for ys in range(0, h, rows_per_chunk):
            ye = min(h, ys + rows_per_chunk)
            stack = np.empty((n, ye - ys, w), dtype=np.float32)
            for i, frame in enumerate(samples):
                stack[i] = _gray_crop(frame, x0, y0 + ys, x1, y0 + ye).astype(np.float32)
            out[ys:ye] = np.median(stack, axis=0).astype(np.float32)

    return out


def _component_features(comp_mask, diff=None, rel=None, offset=(0,0)):
    """Shape and contrast features from a boolean component mask."""
    ys, xs = np.nonzero(comp_mask)
    if xs.size == 0:
        return None

    xs = xs + offset[0]
    ys = ys + offset[1]
    x_mean = float(xs.mean())
    y_mean = float(ys.mean())
    dx = xs.astype(np.float64) - x_mean
    dy = ys.astype(np.float64) - y_mean

    cov = np.array(
        [
            [np.mean(dx * dx), np.mean(dx * dy)],
            [np.mean(dx * dy), np.mean(dy * dy)],
        ],
        dtype=np.float64,
    )

    try:
        eigvals, _ = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None

    lambda_max = float(max(eigvals[-1], 1e-6))
    lambda_min = float(max(eigvals[0], 1e-6))

    # Equivalent rod-like major axis from symmetric covariance.
    major = float(math.sqrt(12.0 * lambda_max))
    minor = float(math.sqrt(12.0 * lambda_min))

    area = int(xs.size)
    mean_diff = float(diff[comp_mask].mean()) if diff is not None else 0.0
    mean_rel = float(rel[comp_mask].mean()) if rel is not None else 0.0

    return {
        "area": area,
        "centroid": (x_mean, y_mean),
        "major": major,
        "minor": minor,
        "lambda_max": lambda_max,
        "lambda_min": lambda_min,
        "mean_diff": mean_diff,
        "mean_rel": mean_rel,
    }


def _component_region(stats, index):
    x, y, w, h = map(int, stats[index,:4])
    return np.s_[y:y+h,x:x+w], (x,y)


def _estimate_background_crop(samples, x0, y0, x1, y1, mask_crop):
    """
    Estimate one arena crop background.

    Criteria:
      - robust temporal median per crop,
      - erode the arena mask to preserve the wall,
      - estimate a local background with morphological closing,
      - identify only small, thin, dark median-domain components well inside the
        true arena interior,
      - replace such static foreground with the local morphological background,
      - never invent animal-like structures.
    """
    h = y1 - y0
    w = x1 - x0

    median0 = _temporal_median_crop(samples, x0, y0, x1, y1)

    mask_bool = np.asarray(mask_crop, dtype=bool)
    if mask_bool.shape != (h, w):
        mask_bool = np.ones((h, w), dtype=bool)

    # Tunable wall preservation: erode by 1-4 px depending on crop size.
    wall_margin = max(1, min(4, int(round(0.01 * min(h, w)))))
    interior_eroded = _erode_mask(mask_bool, wall_margin)
    if interior_eroded.sum() < max(20.0, 0.01 * h * w):
        interior_eroded = mask_bool.astype(bool)
    interior_bool = interior_eroded.astype(bool)

    if interior_bool.sum() < 5:
        return np.clip(np.rint(median0), 0, 65535).astype(np.uint16)

    # Prefer an observed bright, locally uniform pixel when the median is
    # depressed by a body that occupies the same area in most opening frames.
    # Keep the temporal median at the rim and wherever the observations agree.
    high = median0.copy()
    for frame in samples:
        np.maximum(high, _gray_crop(frame, x0, y0, x1, y1), out=high)
    bright = interior_bool & (high-median0 > max(12., float(np.median(median0[interior_bool]))*.045))
    median0[bright] = high[bright]

    # Morphological background estimate.  The kernel must exceed body thickness,
    # not body length; cap it to keep memory/time bounded and avoid wall bleeding.
    close_ksize = int(round(0.075 * min(h, w)))
    close_ksize = max(5, min(91, close_ksize))
    if close_ksize % 2 == 0:
        close_ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    local_bg = cv2.morphologyEx(median0.astype(np.float32), cv2.MORPH_CLOSE, kernel)

    residual = local_bg - median0
    vals = residual[interior_bool]
    if vals.size < 10:
        return np.clip(np.rint(median0), 0, 65535).astype(np.uint16)

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = 1.4826 * mad

    data_scale = max(1.0, float(np.percentile(median0[interior_bool], 99)))
    min_dark_delta = max(4.0, 0.008 * data_scale)
    dark_thresh = max(min_dark_delta, 4.0 * sigma)

    cand = (residual > dark_thresh) & interior_bool
    if not cand.any():
        return np.clip(np.rint(median0), 0, 65535).astype(np.uint16)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8
    )

    interior_area = max(1, int(interior_bool.sum()))
    min_area = 5
    max_area = max(50, int(0.02 * interior_area))
    max_dim = max(h, w)

    exclusion = np.zeros((h, w), dtype=np.uint8)

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        region, origin = _component_region(stats,i)
        comp = labels[region] == i
        feat = _component_features(comp, residual[region], offset=origin)
        if feat is None:
            continue

        major = feat["major"]
        minor = feat["minor"]

        if major < 3.0:
            continue
        if minor > max(10.0, 0.35 * major):
            continue
        if major > 0.75 * max_dim:
            continue
        if major / (minor + 1e-6) < 1.5:
            continue
        if feat["mean_diff"] < dark_thresh:
            continue

        exclusion[region][comp] = 1

    if exclusion.any():
        dil_kernel = np.ones((3, 3), np.uint8)
        exclusion_dil = cv2.dilate(exclusion, dil_kernel, iterations=2)
        excl_bool = exclusion_dil.astype(bool) & interior_bool

        final = median0.copy()
        final[excl_bool] = local_bg[excl_bool]
        final = np.clip(final, 0, 65535)
        return np.rint(final).astype(np.uint16)

    final = np.clip(median0, 0, 65535)
    return np.rint(final).astype(np.uint16)


def estimate_background(samples, arena_list, mask_for_function):
    """
    Estimate a native-uint16 temporal-median background.

    Parameters
    ----------
    samples : list of 2-D grayscale frames
        Small temporal stack, typically 12-15 frames.  Values are preserved in
        their native units; no 8-bit/10-bit metadata scaling is applied.
    arena_list : list of arena descriptors
        Each arena is processed as a bounded bbox crop.
    mask_for_function : callable or None
        Function used to resolve the true arena interior.  Several common
        signatures are attempted.  If unavailable, the bbox interior is used.

    Returns
    -------
    background : np.ndarray, uint16
        Same spatial shape as the input frames, native intensity units.

    Criteria
    --------
    - robust temporal median per arena bbox,
    - wall preservation by eroding the arena mask,
    - cautious correction of small, thin, static dark structures inside the
      true interior using a local morphological background,
    - no synthetic animal-like additions and no dimensional metadata scaling.
    """
    if samples is None or len(samples) == 0:
        raise ValueError("samples must contain at least one frame")

    first = _to_grayscale(samples[0])
    H, W = first.shape[:2]

    bg = np.empty((H, W), dtype=np.uint16)
    init = _to_grayscale(samples[0]).astype(np.float32)
    bg[:] = np.clip(np.rint(init), 0, 65535).astype(np.uint16)

    if arena_list is None or len(arena_list) == 0:
        arenas = [{"bbox": (0, 0, W, H)}]
    else:
        arenas = list(arena_list)

    for arena in arenas:
        bbox = _get_arena_bbox(arena, (H, W))
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            continue

        h = y1 - y0
        w = x1 - x0
        mask_crop = _resolve_arena_mask(mask_for_function, arena, (H, W), bbox)
        if mask_crop.shape != (h, w):
            mask_crop = np.ones((h, w), dtype=bool)

        crop_bg = _estimate_background_crop(samples, x0, y0, x1, y1, mask_crop)
        bg[y0:y1, x0:x1] = crop_bg

    return bg


def body_lengths(samples, background, arenas, mask_for_function):
    """
    Estimate per-arena body length from dark foreground components.

    Returns
    -------
    results : list of dict
        One dict per arena:
          {'length_px': float or None,
           'support': int,
           'observations': int}

    Criteria
    --------
    - per-frame darkness relative to the supplied background,
    - brightness-normalized relative darkness plus adaptive absolute threshold,
    - connected components restricted to the eroded arena interior to avoid wall,
    - component filtering by area, elongation, thickness, and contrast,
    - temporal continuity via centroid/length matching,
    - conservative rejection of ambiguous multiple objects,
    - length from the symmetric covariance major axis in pixels:
          length_px = sqrt(12 * lambda_max)
      reported only when at least three consistent observations survive.
    """
    if samples is None or len(samples) == 0:
        return []

    first = np.asarray(samples[0])
    H, W = first.shape[:2]
    bg = np.asarray(background)
    if bg.shape[:2] != (H, W):
        raise ValueError("background spatial shape must match sample frames")

    if arenas is None:
        arenas = [{"bbox": (0, 0, W, H)}]

    results = []

    for arena in arenas:
        bbox = _get_arena_bbox(arena, (H, W))
        x0, y0, x1, y1 = bbox
        h = y1 - y0
        w = x1 - x0

        if h <= 1 or w <= 1:
            results.append({"length_px": None, "support": 0, "observations": 0})
            continue

        mask_crop = _resolve_arena_mask(mask_for_function, arena, (H, W), bbox)
        if mask_crop.shape != (h, w):
            mask_crop = np.ones((h, w), dtype=bool)

        # Loose wall exclusion, not so strong that a 43 px body touching the
        # arena wall is automatically lost.
        wall_margin = max(1, min(3, int(round(0.01 * min(h, w)))))
        interior_bool = _erode_mask(mask_crop, wall_margin)
        if interior_bool.sum() < max(20, int(0.005 * h * w)):
            interior_bool = mask_crop.astype(bool)
        if interior_bool.sum() < 10:
            results.append({"length_px": None, "support": 0, "observations": 0})
            continue

        bg_crop = bg[y0:y1, x0:x1].astype(np.float32)
        data_scale = max(1.0, float(np.percentile(bg_crop[interior_bool], 99)))

        accepted = []
        prev_centroid = None
        prev_length = None

        for frame in samples:
            gray = _gray_crop(frame, x0, y0, x1, y1).astype(np.float32)
            if gray.shape != (h, w):
                continue

            diff = bg_crop - gray
            denom = np.maximum(bg_crop, 1.0)
            rel = diff / denom

            vals = diff[interior_bool]
            if vals.size < 10:
                continue

            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            sigma = 1.4826 * mad

            abs_thresh = max(4.0, 0.008 * data_scale, 3.0 * sigma)

            rel_vals = rel[interior_bool]
            rel_med = float(np.median(rel_vals))
            rel_mad = float(np.median(np.abs(rel_vals - rel_med)))
            rel_sigma = 1.4826 * rel_mad
            rel_thresh = max(0.05, rel_med + 3.0 * rel_sigma)

            cand = (diff > abs_thresh) & (rel > rel_thresh) & interior_bool
            if not cand.any():
                continue

            num, labels, stats, _ = cv2.connectedComponentsWithStats(
                cand.astype(np.uint8), connectivity=8
            )

            typical_len = (
                float(prev_length) if prev_length is not None else max(18., .32 * min(h,w))
            )
            typical_len = max(5.0, typical_len)

            interior_area = max(1, int(interior_bool.sum()))
            min_area = max(5, int(0.08 * typical_len))
            max_area = max(
                100,
                min(
                    int(0.20 * interior_area),
                    int(6.0 * typical_len * max(3.0, 0.15 * typical_len)),
                ),
            )

            comps = []

            for i in range(1, num):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < min_area or area > max_area:
                    continue

                region, origin = _component_region(stats,i)
                comp = labels[region] == i
                feat = _component_features(comp, diff[region], rel[region], origin)
                if feat is None:
                    continue

                major = feat["major"]
                minor = feat["minor"]

                if major < max(5.,0.18 * typical_len) or major > min(.88 * max(h,w),3.0 * typical_len):
                    continue
                if minor > max(8.0, 0.5 * major):
                    continue
                if feat["area"] < 0.1 * major * minor:
                    continue
                if feat["mean_diff"] < abs_thresh or feat["mean_rel"] < rel_thresh:
                    continue

                elongation = major / (minor + 1e-6)
                score = (
                    feat["mean_diff"]
                    * math.sqrt(float(feat["area"]))
                    * min(elongation, 5.0)
                )

                comps.append(
                    {
                        "centroid": feat["centroid"],
                        "length": major,
                        "minor": minor,
                        "area": feat["area"],
                        "score": score,
                        "mean_diff": feat["mean_diff"],
                        "mean_rel": feat["mean_rel"],
                        "elongation": elongation,
                    }
                )

            if not comps:
                continue

            comps.sort(key=lambda c: c["score"], reverse=True)
            best = comps[0]

            if prev_centroid is not None:
                max_dist = max(2.0 * typical_len, 80.0)
                sigma_d = max(1.0 * typical_len, 30.0)

                for c in comps:
                    d = math.hypot(
                        c["centroid"][0] - prev_centroid[0],
                        c["centroid"][1] - prev_centroid[1],
                    )
                    c["dist"] = d
                    c["match_score"] = c["score"] * math.exp(
                        -0.5 * (d / sigma_d) ** 2
                    )

                comps.sort(key=lambda c: c["match_score"], reverse=True)
                best = comps[0]

                if best.get("dist", float("inf")) > max_dist:
                    continue

            # Conservative ambiguity rejection.
            if len(comps) >= 2:
                second = comps[1]
                d12 = math.hypot(
                    best["centroid"][0] - second["centroid"][0],
                    best["centroid"][1] - second["centroid"][1],
                )

                if d12 > 0.5 * typical_len:
                    if prev_centroid is None and second["score"] > 0.65 * best["score"]:
                        continue
                else:
                    if second["score"] > 0.8 * best["score"]:
                        continue

            accepted.append(
                {
                    "centroid": best["centroid"],
                    "length": best["length"],
                    "area": best["area"],
                    "score": best["score"],
                }
            )
            prev_centroid = best["centroid"]
            prev_length = float(np.median([a["length"] for a in accepted]))

        observations = len(accepted)
        if observations == 0:
            results.append({"length_px": None, "support": 0, "observations": 0})
            continue

        lengths = np.asarray([a["length"] for a in accepted], dtype=np.float64)
        areas = np.asarray([a["area"] for a in accepted], dtype=np.float64)

        if observations >= 3:
            med_len = float(np.median(lengths))
            mad_len = float(np.median(np.abs(lengths - med_len)))
            sigma_len = 1.4826 * mad_len

            if sigma_len > 0:
                keep = np.abs(lengths - med_len) <= max(
                    2.5 * sigma_len, 0.25 * med_len
                )
                if int(keep.sum()) >= 3:
                    lengths = lengths[keep]
                    areas = areas[keep]
                    observations = int(keep.sum())

        if observations < 3:
            length_px = None
        else:
            length_px = float(np.median(lengths))

        support = int(np.median(areas)) if areas.size > 0 else 0
        results.append(
            {
                "length_px": length_px,
                "support": support,
                "observations": observations,
            }
        )

    return results


def centroid(gray, background, valid_mask, typical_length_px, prior_xy):
    """
    Estimate one body centroid from a single frame.

    Parameters
    ----------
    gray : 2-D grayscale frame
    background : 2-D grayscale background, same shape
    valid_mask : 2-D boolean arena mask, same shape
    typical_length_px : float or None
        Typical body length in native pixels.  If None, a conservative default
        of 43 px is used only as a shape prior, not as a dimensional scale.
    prior_xy : (x, y) or None
        Previous centroid in the same coordinate system as the image arrays.

    Returns
    -------
    (x, y, quality) on success, else (None, None, reason).

    Criteria
    --------
    - darkness relative to background with brightness normalization,
    - adaptive absolute and relative thresholds derived from robust frame noise,
    - connected components restricted to the valid arena mask,
    - loose component size/shape gates for ~43 px bodies,
    - prior-based temporal continuity when available,
    - conservative ambiguity rejection when multiple credible objects compete.
    """
    gray_arr = _to_grayscale(gray).astype(np.float32)
    bg_arr = _to_grayscale(background).astype(np.float32)

    if gray_arr.shape != bg_arr.shape:
        return None, None, "shape_mismatch"

    if typical_length_px is None or float(typical_length_px) <= 0:
        typical_len = 43.0
    else:
        typical_len = float(typical_length_px)
    typical_len = max(5.0, typical_len)

    if valid_mask is None:
        valid = np.ones(gray_arr.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask).astype(bool)
        if valid.shape != gray_arr.shape:
            return None, None, "mask_shape_mismatch"

    h, w = gray_arr.shape
    wall_margin = 1 if min(h, w) > 50 else 0
    if wall_margin > 0:
        valid_eroded = _erode_mask(valid, wall_margin)
    else:
        valid_eroded = valid

    if valid_eroded.sum() < 20:
        valid_eroded = valid
    if valid_eroded.sum() < 10:
        return None, None, "small_valid_mask"

    diff = bg_arr - gray_arr
    denom = np.maximum(bg_arr, 1.0)
    rel = diff / denom

    vals = diff[valid_eroded]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = 1.4826 * mad

    data_scale = max(1.0, float(np.percentile(bg_arr[valid_eroded], 99)))
    abs_thresh = max(3.0, 0.006 * data_scale, 3.0 * sigma)

    rel_vals = rel[valid_eroded]
    rel_med = float(np.median(rel_vals))
    rel_mad = float(np.median(np.abs(rel_vals - rel_med)))
    rel_sigma = 1.4826 * rel_mad
    rel_thresh = max(0.04, rel_med + 2.5 * rel_sigma)

    cand = (diff > abs_thresh) & (rel > rel_thresh) & valid_eroded
    if not cand.any():
        return None, None, "no_foreground"

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8
    )

    interior_area = max(1, int(valid_eroded.sum()))
    min_area = max(5, int(0.15 * typical_len))
    max_area = max(
        100,
        min(
            int(0.20 * interior_area),
            int(6.0 * typical_len * max(3.0, 0.15 * typical_len)),
        ),
    )

    comps = []

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        region, origin = _component_region(stats,i)
        comp = labels[region] == i
        feat = _component_features(comp, diff[region], rel[region], origin)
        if feat is None:
            continue

        major = feat["major"]
        minor = feat["minor"]

        if major < 0.25 * typical_len or major > 3.0 * typical_len:
            continue
        if minor > max(8.0, 0.6 * major):
            continue
        if feat["area"] < 0.1 * major * minor:
            continue
        if feat["mean_diff"] < abs_thresh or feat["mean_rel"] < rel_thresh:
            continue

        elongation = major / (minor + 1e-6)

        contrast_score = min(
            1.0,
            max(0.0, (feat["mean_rel"] - rel_thresh) / 0.3) * 0.5
            + max(
                0.0,
                (feat["mean_diff"] - abs_thresh)
                / max(1.0, 0.15 * data_scale),
            )
            * 0.5,
        )
        shape_score = min(1.0, major / typical_len) * min(
            1.0, elongation / 3.0
        )
        area_score = min(
            1.0,
            feat["area"]
            / (0.3 * major * max(3.0, 0.15 * typical_len) + 1.0),
        )

        score = (
            math.sqrt(float(feat["area"]))
            * (0.5 + contrast_score)
            * (0.5 + shape_score)
            * (0.5 + area_score)
        )

        comps.append(
            {
                "centroid": feat["centroid"],
                "area": feat["area"],
                "major": major,
                "minor": minor,
                "mean_diff": feat["mean_diff"],
                "mean_rel": feat["mean_rel"],
                "elongation": elongation,
                "score": score,
            }
        )

    if not comps:
        return None, None, "no_credible_component"

    px = py = None
    if prior_xy is not None:
        try:
            px = float(prior_xy[0])
            py = float(prior_xy[1])
        except (TypeError, ValueError, IndexError):
            px = py = None

    for c in comps:
        if px is not None and py is not None:
            d = math.hypot(c["centroid"][0] - px, c["centroid"][1] - py)
            c["dist"] = d
            sigma_d = max(typical_len, 25.0)
            c["prior_score"] = math.exp(-0.5 * (d / sigma_d) ** 2)
            c["match_score"] = c["score"] * (0.25 + 0.75 * c["prior_score"])
        else:
            c["dist"] = float("inf")
            c["prior_score"] = 1.0
            c["match_score"] = c["score"]

    comps.sort(key=lambda c: c["match_score"], reverse=True)
    best = comps[0]

    if len(comps) >= 2:
        second = comps[1]
        d12 = math.hypot(
            best["centroid"][0] - second["centroid"][0],
            best["centroid"][1] - second["centroid"][1],
        )

        if d12 > 0.5 * typical_len:
            if px is not None and py is not None:
                if (
                    second["prior_score"] > 0.5
                    and second["match_score"] > 0.75 * best["match_score"]
                ):
                    return None, None, "ambiguous"
            else:
                if second["match_score"] > 0.7 * best["match_score"]:
                    return None, None, "ambiguous"
        else:
            if second["match_score"] > 0.8 * best["match_score"]:
                return None, None, "ambiguous_overlap"

    if px is not None and py is not None:
        max_dist = max(3.0 * typical_len, 100.0)
        if best["dist"] > max_dist:
            return None, None, "prior_too_far"

    x = float(best["centroid"][0])
    y = float(best["centroid"][1])

    q_contrast = min(
        1.0, max(0.0, (best["mean_rel"] - rel_thresh) / 0.3)
    ) * 0.5 + min(
        1.0,
        max(
            0.0,
            (best["mean_diff"] - abs_thresh)
            / max(1.0, 0.15 * data_scale),
        ),
    ) * 0.5

    q_shape = min(1.0, best["major"] / typical_len) * min(
        1.0, best["elongation"] / 3.0
    )
    q_area = min(
        1.0,
        best["area"]
        / (0.5 * best["major"] * max(3.0, 0.15 * typical_len) + 1.0),
    )
    q_prior = best["prior_score"] if (px is not None and py is not None) else 1.0

    quality = float(
        np.clip(
            0.35 * q_contrast
            + 0.25 * q_shape
            + 0.20 * q_area
            + 0.20 * q_prior,
            0.0,
            1.0,
        )
    )

    return x, y, quality
