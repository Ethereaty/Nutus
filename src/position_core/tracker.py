import argparse
import csv
import math
import os
import sys
import tempfile
from fractions import Fraction

import numpy as np
import av
import cv2

from detector import locate

HALF_W = 3840
HALF_H = 4320
FULL_W = 7680
FULL_H = 4320
FPS_NUM = 30000
FPS_DEN = 1001
TOL_MM = 1.25
SEAM_MM = 3.0
ROBUST_RUN = 5

SRC_C14 = "c14"
SRC_IMG = "image"
SRC_UNK = "unknown"


def _validate_xy_pairs(arr, name):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must be Nx2")
    if np.any(np.isinf(arr)):
        raise ValueError(f"{name} contains inf")
    nan0 = np.isnan(arr[:, 0])
    nan1 = np.isnan(arr[:, 1])
    if not np.array_equal(nan0, nan1):
        raise ValueError(f"{name}: invalid rows must have nan in both coords")
    return arr


def fuse(c14, image, px_per_mm):
    c14 = _validate_xy_pairs(c14, "c14")
    image = _validate_xy_pairs(image, "image")
    if c14.shape != image.shape:
        raise ValueError("shape mismatch")
    if not np.isfinite(px_per_mm) or px_per_mm <= 0:
        raise ValueError("px_per_mm must be finite > 0")

    N = c14.shape[0]
    if N == 0:
        return np.full((0, 2), np.nan), [], np.zeros(0, dtype=bool)

    tol_px = TOL_MM * float(px_per_mm)
    seam_px = SEAM_MM * float(px_per_mm)

    c_ok = np.isfinite(c14[:, 0]) & np.isfinite(c14[:, 1])
    m_ok = np.isfinite(image[:, 0]) & np.isfinite(image[:, 1])

    d_cm = np.full(N, np.inf, dtype=np.float64)
    both = c_ok & m_ok
    if np.any(both):
        d_cm[both] = np.linalg.norm(c14[both] - image[both], axis=1)

    # Offline scoring validates every observed point belonging to a continuous run.
    adjacent = np.linalg.norm(np.diff(image, axis=0), axis=1) <= tol_px
    boundaries = np.r_[0, np.flatnonzero(~adjacent) + 1, N]
    robust = np.zeros(N, dtype=bool)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start >= ROBUST_RUN:
            robust[start:stop] = m_ok[start:stop]
    agree = d_cm <= tol_px
    points = np.full_like(image, np.nan)
    sources = np.full(N, SRC_UNK, dtype=object)
    # Only replace an original point in frames where it lacks corroboration.
    points[robust] = image[robust]
    sources[robust] = SRC_IMG
    points[agree] = c14[agree]
    sources[agree] = SRC_C14
    valid = np.isfinite(points).all(axis=1)
    break_before = np.ones(N, dtype=bool)
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    transition = sources[1:] != sources[:-1]
    break_before[1:] = (~valid[1:] | ~valid[:-1] | (distance > seam_px)
                        | (transition & (~adjacent | ~(agree[1:] | agree[:-1]))))
    return points, sources, break_before


def path30(points, break_before, start_s, scale):
    points = np.asarray(points, dtype=np.float64)
    break_before = np.asarray(break_before, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be Nx2")
    if break_before.shape != (points.shape[0],):
        raise ValueError("break_before length mismatch")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite > 0")
    if not np.isfinite(start_s):
        raise ValueError("start_s must be finite")

    N = points.shape[0]
    fps = float(FPS_NUM) / float(FPS_DEN)

    def nearest(t):
        k = int(math.floor(t * fps + 0.5))
        if 0 <= k < N:
            return k
        return None

    ks = []
    for j in range(31):
        k = nearest(start_s + j)
        if k is None:
            return None
        ks.append(k)

    k0 = ks[0]
    k1 = ks[-1]
    if k1 <= k0:
        return None

    for k in range(k0, k1 + 1):
        if not (np.isfinite(points[k, 0]) and np.isfinite(points[k, 1])):
            return None

    for k in range(k0 + 1, k1 + 1):
        if break_before[k]:
            return None

    total = 0.0
    for j in range(30):
        a = points[ks[j]]
        b = points[ks[j + 1]]
        total += float(np.linalg.norm(b - a))

    return total / float(scale)


def _read_c14(path, side):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"frame","pts","x","y","quality_flag"} <= set(reader.fieldnames or []):
            raise ValueError(f"{side}: missing C14 columns")
        for k, row in enumerate(reader):
            if int(row["frame"]) != k or int(row["pts"]) != k*1001:
                raise ValueError(f"{side}: wrong source clock/order at {k}")
            x0 = 0 if side == "left" else HALF_W
            x, y = (float(row[axis] or "nan") for axis in ("x","y"))
            valid = row["quality_flag"] == "ok" and x0 <= x < x0 + HALF_W and 0 <= y < HALF_H
            rows.append((x,y) if valid else (np.nan,np.nan))
    if not rows:
        raise ValueError(f"{side}: empty C14")
    return np.asarray(rows)


def _read_clock(path, N):
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise ValueError(f"{path}: empty")
        if header != ["frame", "pts_30000"]:
            raise ValueError(f"{path}: bad header {header}")
        seen = {}
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"{path}: bad row")
            k = int(row[0])
            p = int(row[1])
            if k in seen:
                raise ValueError(f"{path}: duplicate frame")
            seen[k] = p
    if set(seen) != set(range(N)):
        raise ValueError(f"{path}: frames mismatch")
    for k in range(N):
        if seen[k] != k * 1001:
            raise ValueError(f"{path}: pts mismatch at frame {k}")
    return seen


def _fmt(v):
    if not np.isfinite(v):
        return ""
    return repr(float(v))


def _atomic_write_csv(path, rows):
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tracker_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "frame", "pts", "side", "image_x", "image_y",
                "x", "y", "source", "break_before", "original_ok_x","original_ok_y",
            ])
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(path):
            raise FileExistsError(path)
        os.link(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("left_c14_csv")
    p.add_argument("right_c14_csv")
    p.add_argument("--source-clock", help="Native PTS ledger required for a transcoded proxy")
    p.add_argument("output_csv")
    p.add_argument("--px-per-mm", type=float, required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if not np.isfinite(args.px_per_mm) or args.px_per_mm <= 0:
        raise SystemExit("--px-per-mm must be finite > 0")

    out_abs = os.path.realpath(args.output_csv)
    for inp in (
        args.video, args.left_c14_csv, args.right_c14_csv,
        *([args.source_clock] if args.source_clock else []),
    ):
        if os.path.realpath(inp) == out_abs:
            raise SystemExit("output must not overwrite input")
    if os.path.exists(out_abs):
        raise SystemExit("output already exists")

    left_rows = _read_c14(args.left_c14_csv, "left")
    right_rows = _read_c14(args.right_c14_csv, "right")
    N = len(left_rows)
    if len(right_rows) != N:
        raise SystemExit("left/right length mismatch")
    if args.source_clock:
        _read_clock(args.source_clock, N)

    c14_left = left_rows
    c14_right = right_rows

    image_left = np.full((N, 2), np.nan, dtype=np.float64)
    image_right = np.full((N, 2), np.nan, dtype=np.float64)
    cv2.setNumThreads(1)

    container = av.open(args.video)
    try:
        stream = container.streams.video[0]
        codec_name = stream.codec_context.name.lower()
        is_ffv1 = "ffv1" in codec_name

        if is_ffv1 and not args.source_clock:
            raise ValueError("Lossless proxy needs a verified source PTS ledger")
        rate = stream.average_rate
        if rate is None or abs(float(rate) - float(FPS_NUM) / float(FPS_DEN)) > 1e-4:
            raise SystemExit("nominal fps mismatch")

        idx = 0
        for frame in container.decode(stream):
            if idx >= N:
                raise SystemExit("video has more frames than C14")

            bgr = frame.to_ndarray(format="bgr24")
            if bgr.ndim != 3 or bgr.shape[2] != 3:
                raise SystemExit("unexpected frame format")

            H, W = bgr.shape[:2]
            if W % 2 != 0:
                raise SystemExit("odd frame width")
            if W*FULL_H != H*FULL_W or W < 960 or H < 540:
                raise SystemExit(f"unexpected full-field geometry {W} by {H}")

            half_w = W // 2
            left_img = np.ascontiguousarray(bgr[:, :half_w])
            right_img = np.ascontiguousarray(bgr[:, half_w:])

            rl = locate(left_img)
            if rl is not None:
                x, y = rl
                if not (np.isfinite(x) and np.isfinite(y)):
                    raise SystemExit("locate returned non-finite")
                image_left[idx] = (float(x), float(y))

            rr = locate(right_img)
            if rr is not None:
                x, y = rr
                if not (np.isfinite(x) and np.isfinite(y)):
                    raise SystemExit("locate returned non-finite")
                image_right[idx] = (float(x) + HALF_W, float(y))

            pts = frame.pts
            tb = getattr(frame, "time_base", None)
            if tb is None:
                tb = stream.time_base
            if pts is None or tb is None:
                raise SystemExit("missing pts")
            original_time = Fraction(idx*1001, 30000)
            timestamp = pts * tb
            if is_ffv1:
                # FFV1 proxy was encoded at 29.97 with a 1 ms container tick.
                # Verify its own ticks, displacement from original PTS, and external source ledger.
                nominal = Fraction(idx,1)/rate
                if abs(timestamp - nominal) > tb/2 or abs(timestamp-original_time) > tb:
                    raise ValueError(f"proxy PTS mismatch at frame {idx}")
            elif timestamp != original_time:
                raise ValueError(f"source PTS mismatch at frame {idx}")

            if args.verbose:
                print(f"frame {idx} pts {pts}", file=sys.stderr)

            idx += 1

        if idx != N:
            raise SystemExit("video has fewer frames than C14")
    finally:
        container.close()

    pts_left, src_left, brk_left = fuse(c14_left, image_left, args.px_per_mm)
    pts_right, src_right, brk_right = fuse(c14_right, image_right, args.px_per_mm)

    rows = []
    for k in range(N):
        pts = k * 1001
        rows.append([
            k, pts, "left",
            _fmt(image_left[k, 0]), _fmt(image_left[k, 1]),
            _fmt(pts_left[k, 0]), _fmt(pts_left[k, 1]),
            src_left[k], int(brk_left[k]), _fmt(c14_left[k,0]), _fmt(c14_left[k,1]),
        ])
        rows.append([
            k, pts, "right",
            _fmt(image_right[k, 0]), _fmt(image_right[k, 1]),
            _fmt(pts_right[k, 0]), _fmt(pts_right[k, 1]),
            src_right[k], int(brk_right[k]), _fmt(c14_right[k,0]), _fmt(c14_right[k,1]),
        ])

    _atomic_write_csv(out_abs, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
