"""Read a Nutus reuse file without the tracker or video. Requires NumPy and OpenCV."""
import argparse
import csv
import json
import sqlite3
import sys
import zlib
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np


def open_data(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def metadata(db):
    info = json.loads(db.execute("SELECT json FROM metadata").fetchone()[0])
    if info["schema"] != "nutus.reuse.v1":
        raise ValueError("Unsupported Nutus export")
    return info


def decode(row):
    """Return crop, absolute external contours and absolute axis. Missing objects are None."""
    mask = contours = line = None
    if row["mask_status"] == "ok":
        w, h = row["w"], row["h"]
        bits = np.frombuffer(zlib.decompress(row["mask"]), dtype=np.uint8)
        if len(bits) != (w*h+7)//8:
            raise ValueError("Mask size mismatch")
        mask = np.unpackbits(bits, count=w*h).reshape(h, w)
        if int(mask.sum()) != row["area_px"]:
            raise ValueError("Mask area mismatch")
    if row["contour_status"] == "ok":
        delta = np.frombuffer(zlib.decompress(row["contours"]), dtype="<i4").reshape(-1, 2)
        xy = delta.cumsum(axis=0, dtype=np.int32)
        contours, start = [], 0
        for stop in np.flatnonzero((xy == -1).all(axis=1)):
            if stop == start:
                raise ValueError("Empty contour")
            contours.append(xy[start:stop])
            start = stop + 1
        if start != len(xy) or not contours:
            raise ValueError("Incomplete contour")
    if row["centerline_status"] == "ok":
        line = np.frombuffer(row["centerline"], dtype="<f4").reshape(50, 2)
    return mask, contours, line


def relative_depth(contours, major):
    """Largest external contour's deepest convexity defect / inertia major axis."""
    if not contours or not major or not np.isfinite(major) or major <= 0:
        return None
    contour = max(contours, key=cv2.contourArea)
    try:
        if len(contour) < 4:
            return 0.0
        hull = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull) if len(hull) >= 3 else None
        return 0.0 if defects is None else float(defects.reshape(-1, 4)[:, 3].max()) / (256 * major)
    except cv2.error:
        return None


def measurements(db, arena=None):
    info = metadata(db)
    if arena is not None and arena not in info["arena_ids"]:
        raise ValueError("Unknown arena")
    query = "SELECT * FROM samples"
    if arena is not None:
        query += " WHERE arena=?"
    for row in db.execute(query+" ORDER BY arena,source_frame", () if arena is None else (arena,)):
        _, contours, _ = decode(row)
        depth = relative_depth(contours, row["major_px"])
        state = row["contour_status"]
        if state == "ok" and depth is None:
            state = "invalid_major" if not row["major_px"] else "defect_error"
        yield (info["recording_id"], row["animal_id"], row["arena"], row["source_frame"],
               row["time_s"], depth, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--arena")
    args = parser.parse_args()
    with open_data(args.database) as connection:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["recording_id", "animal_id", "arena", "source_frame", "time_s",
                         "relative_depth", "depth_status"])
        writer.writerows(measurements(connection, args.arena))
