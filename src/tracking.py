import argparse
import csv
import json
import os
import sys
import time
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_geometry(obj):
    def from_dict(d):
        if all(k in d for k in ("cx", "cy", "rx", "ry")):
            return [[float(d["cx"]), float(d["cy"]), float(d["rx"]), float(d["ry"])]]
        return None

    def walk(x):
        if isinstance(x, list):
            if len(x) == 4 and all(isinstance(v, (int, float)) for v in x):
                return [[float(v) for v in x]]
            out = []
            for item in x:
                r = walk(item)
                if r:
                    out.extend(r)
            return out
        if isinstance(x, dict):
            r = from_dict(x)
            if r:
                return r
            for key in ("ellipses", "geometry", "sides", "pools", "arrays", "items"):
                if key in x:
                    r = walk(x[key])
                    if r:
                        return r
            out = []
            for v in x.values():
                r = walk(v)
                if r:
                    out.extend(r)
            return out
        return []

    return walk(obj)


def make_pool_mask(bg_shape, ellipse_native, native_w, native_h):
    bg_h, bg_w = int(bg_shape[0]), int(bg_shape[1])
    if bg_h <= 0 or bg_w <= 0:
        raise RuntimeError(f"invalid background shape: {bg_shape}")

    cx, cy, rx, ry = [float(v) for v in ellipse_native]
    sx = bg_w / float(native_w)
    sy = bg_h / float(native_h)
    cx_s = cx * sx
    cy_s = cy * sy
    rx_s = rx * sx
    ry_s = ry * sy
    if rx_s <= 0 or ry_s <= 0:
        raise RuntimeError(f"invalid ellipse radii: {ellipse_native}")

    yy, xx = np.ogrid[0:bg_h, 0:bg_w]
    mask = (((xx - cx_s) / rx_s) ** 2 + ((yy - cy_s) / ry_s) ** 2 <= 1.0)
    return mask.astype(np.uint8)


def read_native_y(frame):
    plane = frame.planes[0]
    h = int(frame.height)
    w = int(frame.width)
    if h <= 0 or w <= 0:
        raise RuntimeError("empty frame")
    line_size = int(plane.line_size)
    buffer_size = int(getattr(plane, "buffer_size", line_size * h))
    buf = np.frombuffer(plane, dtype=np.dtype("<u2"), count=buffer_size // 2)
    stride = line_size // 2
    if buf.size != h * stride:
        stride = buf.size // h
    if stride < w:
        raise RuntimeError("plane stride smaller than width")
    arr = buf.reshape((h, stride))[:, :w]
    if frame.format.name=="p010le":
        return np.right_shift(arr,6)
    if frame.format.name!="yuv420p10le": raise ValueError(frame.format.name)
    return arr


def compute_moments(mask, x0, y0):
    ys, xs = np.nonzero(mask)
    area = int(xs.size)
    if area == 0:
        return None

    gx = xs.astype(np.float64) + float(x0) + 0.5
    gy = ys.astype(np.float64) + float(y0) + 0.5
    cx = float(gx.mean())
    cy = float(gy.mean())

    if area > 1:
        cov = np.cov(np.vstack([gx, gy]), ddof=1)
        vals, _ = np.linalg.eigh(cov)
        vals = np.sort(vals)[::-1]
        l1, l2 = float(vals[0]), float(vals[1])
        major = float(4.0 * np.sqrt(max(l1, 0.0)))
        minor = float(4.0 * np.sqrt(max(l2, 0.0)))
        angle = float(
            0.5 * np.degrees(np.arctan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1]))
        )
        angle = angle % 180.0
    else:
        major = 0.0
        minor = 0.0
        angle = 0.0

    return {
        "x": cx,
        "y": cy,
        "area": area,
        "major": major,
        "minor": minor,
        "angle": angle,
    }


def contact_fraction(mask, x0, y0, ellipse_native, contact_band_px):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None

    gx = xs.astype(np.float64) + float(x0) + 0.5
    gy = ys.astype(np.float64) + float(y0) + 0.5
    cx, cy, rx, ry = [float(v) for v in ellipse_native]
    if rx <= 0 or ry <= 0:
        raise RuntimeError(f"invalid ellipse radii: {ellipse_native}")

    dx = gx - cx
    dy = gy - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    denom = np.sqrt((cos_t / rx) ** 2 + (sin_t / ry) ** 2)
    r_ellipse = 1.0 / denom
    dist = np.abs(r - r_ellipse)
    contact = dist <= float(contact_band_px)
    return float(contact.mean())


def read_mask(mask_path, row, shape):
    if row is None:
        return None

    def get(k):
        if isinstance(row, dict):
            return row.get(k)
        return None

    offset = get("offset")
    nbytes = get("nbytes")
    if offset is None or nbytes is None:
        return None
    if str(offset).strip() == "" or str(nbytes).strip() == "":
        return None

    offset = int(offset)
    nbytes = int(nbytes)
    x0 = int(row["x0"])
    y0 = int(row["y0"])
    w = int(row["w"])
    h = int(row["h"])

    with open(mask_path, "rb") as f:
        f.seek(offset)
        compressed = f.read(nbytes)
    if len(compressed) != nbytes:
        raise RuntimeError("short mask read")

    packed = zlib.decompress(compressed)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    if bits.size < w * h:
        raise RuntimeError("mask bits too short")
    crop = bits[: w * h].reshape((h, w)).astype(np.uint8)
    full = np.zeros(shape, dtype=np.uint8)
    full[y0 : y0 + h, x0 : x0 + w] = crop
    return full


def write_metadata(out_dir, meta):
    path = Path(out_dir) / "metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)


def open_container(video_path):
    import av

    cfg=load_json(SCRIPT_DIR/"config.json")["runner"]
    container = av.open(str(video_path))
    if not container.streams.video:
        raise RuntimeError("no video stream")
    stream = container.streams.video[0]
    try:
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = cfg["decoder_threads"]
    except Exception:
        pass
    return container, stream


def process(video_path, bg_path, geom_path, out_path, meta):
    bg_id = bg_path.name
    geom_id = geom_path.name
    if not bg_path.exists():
        raise RuntimeError(f"missing background asset: {bg_path}")
    if not geom_path.exists():
        raise RuntimeError(f"missing geometry asset: {geom_path}")

    config_path = SCRIPT_DIR / "config.json"
    if config_path.exists():
        config = load_json(config_path)
    else:
        config = {}
    kernel_cfg = config.get("kernel", {}) or {}
    runner_cfg = config.get("runner", {}) or {}
    contact_band_px = float(
        runner_cfg.get("contact_band_px", kernel_cfg.get("contact_band_px", 0.0))
    )

    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:
        pass

    import hashlib
    meta["configuration_sha256"]=hashlib.sha256(config_path.read_bytes()).hexdigest()
    meta["kernel_sha256"]=hashlib.sha256((SCRIPT_DIR/"kernel.py").read_bytes()).hexdigest()
    meta["side_map"]={"0":"L","1":"R"}
    meta["decoder"]="CPU / PyAV"
    meta["video_path"] = video_path.name
    meta["source_size_bytes"] = video_path.stat().st_size
    meta["bg_id"] = bg_id
    meta["geometry_id"] = geom_id

    container, stream = open_container(video_path)
    try:
        fmt = stream.codec_context.format
        if fmt is None or fmt.name not in ("yuv420p10le","p010le","videotoolbox_vld"):
            raise RuntimeError(
                f"unexpected pixel format: {fmt.name if fmt else None}"
            )
        codec_name = (stream.codec_context.name or "").lower()
        if "hevc" not in codec_name and "h265" not in codec_name:
            raise RuntimeError(f"unexpected codec: {stream.codec_context.name}")
        if stream.time_base != Fraction(1, 30000):
            raise RuntimeError(f"unexpected time_base: {stream.time_base}")
        first_frame = next(container.decode(stream))
        if first_frame.pts is None:
            raise RuntimeError("first frame has no pts")
        first_pts = int(first_frame.pts)
        native_w = int(first_frame.width)
        native_h = int(first_frame.height)
        stream_frames = (
            int(stream.frames) if stream.frames and stream.frames > 0 else None
        )
    finally:
        container.close()

    meta["native_width"] = native_w
    meta["native_height"] = native_h
    meta["first_pts"] = first_pts
    meta["stream_frames"] = stream_frames
    meta["time_base"] = str(Fraction(1, 30000))

    bg = np.load(bg_path,mmap_mode="r")
    if bg.ndim != 2:
        raise RuntimeError(f"background must be 2D, got shape {bg.shape}")

    geometry = parse_geometry(load_json(geom_path))
    if len(geometry) == 0:
        raise RuntimeError("no geometry ellipses found")
    for ell in geometry:
        if float(ell[2]) <= 0 or float(ell[3]) <= 0:
            raise RuntimeError(f"invalid geometry ellipse: {ell}")

    n_sides = len(geometry)
    if n_sides != 2:raise ValueError("Expected exactly two pools")
    previous = [None, None]

    import kernel

    side_files = []
    t0 = None
    t1 = None
    processed = 0
    decoded_total = 0
    last_pts = None
    start_frame = 0
    max_frames = None
    full_run = start_frame == 0 and max_frames is None
    errors = []

    try:
        for side in range(n_sides):
            frames_path = out_path / f"side_{side}_frames.csv"
            masks_csv_path = out_path / f"side_{side}_masks.csv"
            mask_bin_path = out_path / f"side_{side}_masks.bin"
            frames_f = open(frames_path, "w", newline="", encoding="utf-8")
            masks_csv_f = open(masks_csv_path, "w", newline="", encoding="utf-8")
            mask_bin_f = open(mask_bin_path, "wb")
            frames_w = csv.writer(frames_f)
            masks_w = csv.writer(masks_csv_f)
            frames_w.writerow(
                [
                    "frame",
                    "time_s",
                    "pts",
                    "x",
                    "y",
                    "area",
                    "major",
                    "minor",
                    "angle",
                    "wall_contact",
                    "quality_flag",
                    "reason",
                ]
            )
            masks_w.writerow(["frame", "offset", "nbytes", "x0", "y0", "w", "h"])
            side_files.append(
                {
                    "frames_f": frames_f,
                    "masks_csv_f": masks_csv_f,
                    "mask_bin_f": mask_bin_f,
                    "frames_w": frames_w,
                    "masks_w": masks_w,
                }
            )

        container, stream = open_container(video_path)
        try:
            if stream.time_base != Fraction(1, 30000):
                raise RuntimeError(f"unexpected time_base: {stream.time_base}")

            target_pts = first_pts + start_frame * 1001
            if start_frame > 0:
                container.seek(
                    target_pts, stream=stream, any_frame=False, backward=True
                )

            expected_idx = None
            last_idx_after_seek = None
            t0 = time.perf_counter()

            for frame in container.decode(stream):
                pts = frame.pts
                if pts is None:
                    raise RuntimeError("decoded frame has no pts")
                pts = int(pts)
                delta = pts - first_pts
                if delta % 1001 != 0:
                    raise RuntimeError(
                        f"frame pts {pts} not on lattice "
                        f"(first_pts={first_pts}, delta={delta})"
                    )
                idx = delta // 1001

                if start_frame > 0 and idx < start_frame:
                    if (
                        last_idx_after_seek is not None
                        and idx != last_idx_after_seek + 1
                    ):
                        raise RuntimeError(
                            f"discontinuity after seek: expected idx "
                            f"{last_idx_after_seek + 1}, got {idx}"
                        )
                    last_idx_after_seek = idx
                    decoded_total += 1
                    continue

                if expected_idx is None:
                    expected_idx = idx
                    if idx != start_frame:
                        raise RuntimeError(
                            f"expected to start at frame {start_frame}, got {idx}"
                        )
                else:
                    if idx != expected_idx:
                        raise RuntimeError(
                            f"frame continuity error: expected {expected_idx}, got {idx}"
                        )

                if max_frames is not None and processed >= max_frames:
                    break

                gray = read_native_y(frame)
                time_s = float(pts) * float(stream.time_base)

                for side in range(n_sides):
                    result = kernel.candidate(
                        gray, bg, geometry[side], previous[side], kernel_cfg
                    )
                    if not (isinstance(result, tuple) and len(result) == 4):
                        raise RuntimeError(
                            "kernel.candidate must return a 4-tuple"
                        )
                    mask_info, next_previous, flag, reason = result
                    previous[side] = next_previous
                    sf = side_files[side]
                    quality_flag = "" if flag is None else str(flag)
                    reason_s = "" if reason is None else str(reason)

                    if mask_info is not None:
                        if not (
                            isinstance(mask_info, tuple) and len(mask_info) == 3
                        ):
                            raise RuntimeError(
                                "mask_info must be (x0,y0,mask) or None"
                            )
                        x0, y0, mask = mask_info
                        x0 = int(x0)
                        y0 = int(y0)
                        mask = np.asarray(mask)
                        if mask.dtype != np.uint8:
                            mask = mask.astype(np.uint8)
                        if mask.ndim != 2:
                            raise RuntimeError("mask must be 2D")
                        if not np.all((mask == 0) | (mask == 1)):
                            raise RuntimeError("mask must contain only 0/1")
                        h, w = mask.shape
                        if min(x0,y0)<0 or x0+w>native_w or y0+h>native_h:raise ValueError("invalid source bbox")
                        mom = compute_moments(mask, x0, y0)
                        if mom is None:
                            row = [
                                idx,
                                f"{time_s:.9f}",
                                pts,
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                quality_flag,
                                reason_s,
                            ]
                            sf["frames_w"].writerow(row)
                            sf["masks_w"].writerow(
                                [idx, "", "", "", "", "", ""]
                            )
                        else:
                            wall_contact = contact_fraction(
                                mask,
                                x0,
                                y0,
                                geometry[side],
                                contact_band_px,
                            )
                            packed = np.packbits(mask.ravel())
                            compressed = zlib.compress(
                                packed.tobytes(), level=9
                            )
                            offset = sf["mask_bin_f"].tell()
                            nbytes = len(compressed)
                            sf["mask_bin_f"].write(compressed)
                            row = [
                                idx,
                                f"{time_s:.9f}",
                                pts,
                                f"{mom['x']:.6f}",
                                f"{mom['y']:.6f}",
                                mom["area"],
                                f"{mom['major']:.6f}",
                                f"{mom['minor']:.6f}",
                                f"{mom['angle']:.6f}",
                                (
                                    ""
                                    if wall_contact is None
                                    else f"{wall_contact:.6f}"
                                ),
                                quality_flag,
                                reason_s,
                            ]
                            sf["frames_w"].writerow(row)
                            sf["masks_w"].writerow(
                                [idx, offset, nbytes, x0, y0, w, h]
                            )
                    else:
                        row = [
                            idx,
                            f"{time_s:.9f}",
                            pts,
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            quality_flag,
                            reason_s,
                        ]
                        sf["frames_w"].writerow(row)
                        sf["masks_w"].writerow([idx, "", "", "", "", "", ""])

                    sf["frames_f"].flush()
                    sf["masks_csv_f"].flush()
                    sf["mask_bin_f"].flush()

                processed += 1
                decoded_total += 1
                last_pts = pts
                expected_idx += 1

                if max_frames is not None and processed >= max_frames:
                    break

            t1 = time.perf_counter()
        finally:
            container.close()
    finally:
        for sf in side_files:
            try:
                sf["frames_f"].close()
            except Exception:
                pass
            try:
                sf["masks_csv_f"].close()
            except Exception:
                pass
            try:
                sf["mask_bin_f"].close()
            except Exception:
                pass

        if t0 is not None and "elapsed_decode_process_s" not in meta:
            meta["elapsed_decode_process_s"] = (
                t1 if t1 is not None else time.perf_counter()
            ) - t0

        if "frame_accounting" not in meta:
            meta["frame_accounting"] = {
                "start_frame": start_frame,
                "requested_frames": max_frames,
                "frames_processed": processed,
                "frames_decoded": decoded_total,
                "last_pts": last_pts,
                "stream_frames": stream_frames,
                "full_run": full_run,
                "incomplete": None,
            }

    if t0 is not None:
        meta["elapsed_decode_process_s"] = (
            t1 if t1 is not None else time.perf_counter()
        ) - t0
    else:
        meta["elapsed_decode_process_s"] = 0.0

    incomplete = False
    if max_frames is not None and processed < max_frames:
        incomplete = True
        errors.append(f"requested {max_frames} frames, processed {processed}")
    if full_run and stream_frames is not None and processed != stream_frames:
        incomplete = True
        errors.append(
            f"full run incomplete: stream.frames={stream_frames}, "
            f"processed={processed}"
        )

    meta["frame_accounting"] = {
        "start_frame": start_frame,
        "requested_frames": max_frames,
        "frames_processed": processed,
        "frames_decoded": decoded_total,
        "last_pts": last_pts,
        "stream_frames": stream_frames,
        "full_run": full_run,
        "incomplete": incomplete,
    }
    meta['next_previous']=previous
    meta["partial"] = not full_run
    meta["errors"] = errors

    if incomplete:
        meta["exit_status"] = "error"
        raise RuntimeError("; ".join(errors))

    meta["exit_status"] = "success"
