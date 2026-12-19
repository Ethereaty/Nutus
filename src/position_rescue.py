"""Opt-in image position rescue using the frozen association and colour detector."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from arena import mask_for
from media import to_bgr
from public_io import write_rows

_core_path = str(Path(__file__).with_name("position_core"))
sys.path.insert(0, _core_path)
try:
    from detector import locate
    from tracker import fuse, TOL_MM, SEAM_MM
finally:
    sys.path.remove(_core_path)

FIELDS = ("frame", "time_s", "arena", "observed_x_px", "observed_y_px",
          "image_x_px", "image_y_px", "x_px", "y_px", "source", "break_before")


def merge_public_positions(observed, candidates, scale):
    """Use the published eligibility rule, but never replace a valid tracker point."""
    points, _, _ = fuse(observed, candidates, 1/scale)
    if not len(points):
        return points, [], np.zeros(0, dtype=bool)
    measured = np.isfinite(observed).all(axis=1)
    points[measured] = observed[measured]
    valid = np.isfinite(points).all(axis=1)
    kind = np.where(measured, "tracker", np.where(valid, "image", "unknown"))
    clean_delta = np.linalg.norm(np.diff(points, axis=0), axis=1)*scale
    image_delta = np.linalg.norm(np.diff(candidates, axis=0), axis=1)*scale
    agree = np.linalg.norm(observed-candidates, axis=1)*scale <= TOL_MM
    transition = kind[1:] != kind[:-1]
    breaks = np.r_[True, ~valid[1:] | ~valid[:-1] | (clean_delta>SEAM_MM)
                     | (transition & (~(image_delta<=TOL_MM) | ~(agree[1:] | agree[:-1])))]
    return points, kind, breaks


def _native_half(frame, side):
    middle = frame.shape[1] // 2
    return locate(np.ascontiguousarray(frame[:, side*middle:(side+1)*middle]))


def _map_to_detector(area, shape):
    # Map the fitted rim to the fixed detector's working field.
    cx, cy, rx, ry = area["ellipse"]
    sx, sy = 209/rx, 209/ry
    matrix = np.array([[sx, 0., 239.5-cx*sx], [0., sy, 269.5-cy*sy]])
    return matrix, np.linalg.inv(np.vstack((matrix, [0., 0., 1.]))), mask_for(shape, area)


def run(source, tracked, areas, metadata, mm_per_px):
    scale = float(mm_per_px)
    tables = []
    for side in range(len(areas)):
        with (tracked/f"side_{side}_frames.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        observed = np.full((len(rows), 2), np.nan)
        for index, row in enumerate(rows):
            if row["quality_flag"] == "ok" and row["x"] and row["y"]:
                observed[index] = (float(row["x"]), float(row["y"]))
        tables.append((rows, observed, np.full_like(observed, np.nan)))
    reference = (metadata["reference_clock"] and metadata.get("original_halves", False) and len(areas)==2
                 and all(a["shape"] != "polygon" for a in areas)
                 and (source.width, source.height) == (7680, 4320))
    maps = [None if reference or area["shape"] == "polygon"
            else _map_to_detector(area, (source.height, source.width)) for area in areas]
    for index, _, _, decoded in source.iter_frames():
        bgr = to_bgr(decoded)
        for side, ((_, _, candidates), mapping) in enumerate(zip(tables, maps, strict=True)):
            if metadata["measurements"][side]["mode"] == "refused":
                continue
            if reference:
                point = _native_half(bgr, side)
                if point is not None:
                    candidates[index] = (point[0] + side * (source.width//2), point[1])
            elif mapping is not None:
                matrix, inv, valid = mapping
                normalized = cv2.warpAffine(bgr, matrix, (480,540), flags=cv2.INTER_AREA,
                                            borderMode=cv2.BORDER_REPLICATE)
                point = locate(normalized)
                if point is not None:
                    px, py = inv[:2] @ [point[0]/8-.5, point[1]/8-.5, 1]
                    x, y = round(px), round(py)
                    if 0 <= y < valid.shape[0] and 0 <= x < valid.shape[1] and valid[y,x]:
                        candidates[index] = (px+.5, py+.5)
    def fmt(value):
        return repr(float(value)) if np.isfinite(value) else ""
    for side, (rows, observed, candidates) in enumerate(tables):
        points, provenance, breaks = merge_public_positions(observed, candidates, scale)
        values = []
        for index, (row, point, kind, cut) in enumerate(zip(rows, points, provenance, breaks, strict=True)):
            values.append(dict(zip(FIELDS, (
                row["frame"], row["time_s"], areas[side]["id"], *map(fmt, observed[index]),
                *map(fmt, candidates[index]), *map(fmt, point),
                kind, int(cut)), strict=True)))
        write_rows(tracked/f"side_{side}_positions.csv", FIELDS, values)
    metadata["position_rescue"] = {"enabled": True, "association": "preserve_qualified_tracker_v1",
                                    "skipped_arenas": [a["id"] for a,m in zip(areas,maps) if not reference and m is None]}
