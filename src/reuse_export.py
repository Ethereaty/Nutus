"""Package already tracked observations. No decoding, association or re-tracking."""
import csv
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import zlib
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from legacy_extractor import positive_tracks
from public_io import read_tracking
from public_measurement import validate_positions

SCHEMA = """
PRAGMA user_version=1;
CREATE TABLE metadata (json TEXT NOT NULL);
CREATE TABLE arenas (arena TEXT PRIMARY KEY, animal_id TEXT, geometry_json TEXT);
CREATE TABLE observations (
    arena TEXT NOT NULL REFERENCES arenas, source_frame INTEGER NOT NULL,
    time_s REAL NOT NULL, pts INTEGER, mode TEXT, quality_flag TEXT, reason TEXT,
    x_px REAL, y_px REAL, position_source TEXT, position_status TEXT, break_before INTEGER,
    mask_status TEXT, contour_status TEXT, centerline_status TEXT,
    x0 INTEGER, y0 INTEGER, w INTEGER, h INTEGER, area_px INTEGER, major_px REAL,
    mask BLOB, contours BLOB, centerline BLOB, axis_method TEXT, axis_quality REAL,
    PRIMARY KEY(arena,source_frame)
);
CREATE VIEW samples AS SELECT a.animal_id, o.*,
    CASE WHEN mask_status='ok' THEN x_px END AS mask_centroid_x_px,
    CASE WHEN mask_status='ok' THEN y_px END AS mask_centroid_y_px
    FROM observations o JOIN arenas a USING(arena);
"""


def add_parser(sub):
    p = sub.add_parser("export", help="Package saved tracking data for offline analysis")
    p.add_argument("--clip-dir", type=Path, required=True, help="One directory produced by track or run")
    p.add_argument("--out", type=Path, required=True, help="New SQLite database")
    p.add_argument("--arena", action="append", help="Exact arena ID, repeatable (default: all)")
    p.add_argument("--animals", type=Path, help="JSON mapping arena IDs to user-assigned animal IDs")
    p.add_argument("--every", type=int, default=1, help="Keep every Nth tracking row from the first")
    p.add_argument("--centerline", choices=("direct", "v2", "none"), default="direct",
                   help="Independent mask axis, full temporal axes pass (more memory), or skip")


def rows(stack, path):
    handle = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
    return csv.DictReader(handle)


def shape_fields(row, box, blob, meta, axis, temporal, index):
    mode = row.get("mode", "full")
    status = row.get("morphology_status", "")
    if meta.get("quick_mode"):
        status = "quick_mode"
    elif mode != "full":
        status = "low_resolution" if mode == "centroid" else "detection_failed"
    elif row["quality_flag"] != "ok":
        status = "tracking_quality"
    elif status.startswith("unavailable"):
        status = status.partition(":")[2].strip() or "unavailable"
    elif not int(box["nbytes"] or 0):
        status = "no_mask"
    else:
        status = "ok"
    if status != "ok":
        return [status, status, status] + [None]*11

    x, y, w, h = (int(box[k]) for k in ("x0", "y0", "w", "h"))
    if (min(x, y, int(box["offset"])) < 0 or min(w, h, int(box["nbytes"])) <= 0
            or x+w > meta["native_width"] or y+h > meta["native_height"]):
        raise ValueError("Invalid tracking crop")
    from bend import unpack
    mask = unpack(box, blob)
    area = int(mask.sum())
    if not area or area != int(row["area"]):
        raise ValueError("Mask area mismatch")
    moments = cv2.moments(mask, binaryImage=True)
    for coord, origin, key in (("x", x, "m10"), ("y", y, "m01")):
        if abs(float(row[coord]) - (origin + .5 + moments[key]/area)) > 1e-5:
            raise ValueError("Mask and tracking centroid disagree")
    major = float(row["major"]) if row["major"] else None
    if major is not None and (not math.isfinite(major) or major <= 0):
        major = None
    packed = zlib.compress(np.packbits(mask, axis=None).tobytes())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # A negative pair terminates each chain; all valid pixel indices are nonnegative.
    chains = [np.vstack((c[:, 0, :] + [x, y], [-1, -1])) for c in contours]
    outlines = None
    if chains:
        coords = np.vstack(chains)
        outlines = zlib.compress(np.diff(coords, axis=0, prepend=[[0, 0]]).astype("<i4").tobytes())
    line = method = quality = None
    if axis == "none":
        state = "not_requested"
    elif not positive_tracks(row, box):
        state = "invalid_tracking"
    elif axis == "v2":
        state = temporal["flags"][temporal["flag"][index]]
        if state == "ok":
            line = temporal["v2"][index]
            method = ("none", "direct", "prior", "graph")[temporal["method"][index]]
            quality = float(temporal["quality"][index])
    else:
        from bend import geometry
        from centerlines import sample
        body, reason = geometry(mask)
        if body is None:
            state = reason
        else:
            state = "ok"
            line = sample(body["path"]) + [x, y]
            method, quality = "direct", float(body["coverage"])
    if line is not None:
        if not np.isfinite(line).all() or line.shape != (50, 2):
            raise ValueError("Invalid centerline")
        line = np.asarray(line, dtype="<f4").tobytes()
    return ["ok", "ok" if outlines else "no_contour", state, x, y, w, h, area,
            major, packed, outlines, line, method, quality]


def arena_rows(tracked, meta, index, arena, every, axis):
    prefix = f"side_{index}_"
    path = tracked / (prefix + "positions.csv")
    rescue = path.is_file()
    if not rescue and meta.get("position_rescue", {}).get("enabled"):
        raise ValueError("Missing saved positions")
    blob_path = tracked / (prefix + "masks.bin")
    temporal = None
    with ExitStack() as stack:
        frames = rows(stack, tracked / (prefix + "frames.csv"))
        boxes = rows(stack, tracked / (prefix + "masks.csv"))
        blob = stack.enter_context(blob_path.open("rb"))
        if axis == "v2" and not meta.get("quick_mode"):
            frames, boxes = list(frames), list(boxes)
            if len(frames) != len(boxes):
                raise ValueError("Mismatched frame and mask counts")
            from centerlines import sequence
            temporal = sequence(frames, boxes, blob_path)
        streams = [frames, boxes]
        if rescue:
            streams.append(rows(stack, path))
        last_frame = last_time = -1
        time_base = Fraction(meta["time_base"]) if meta.get("time_base") else None
        for j, (row, box, *positions) in enumerate(zip(*streams, strict=True)):
            frame, t = int(row["frame"]), float(row["time_s"])
            pts = int(row["pts"]) if row.get("pts") else None
            if (frame != int(box["frame"]) or frame <= last_frame or not math.isfinite(t)
                    or t <= last_time or (not meta.get("quick_mode") and frame != j)):
                raise ValueError(f"Inconsistent frame or time at row {j}")
            if j == 0:
                if frame != 0 or abs(t) > 1e-7:
                    raise ValueError("Tracking must start at source frame and time zero")
                initial_pts = pts
            if time_base and initial_pts is not None:
                if pts is None or abs(float((pts-initial_pts)*time_base)-t) > 1e-7:
                    raise ValueError(f"Time disagrees with PTS at frame {frame}")
            last_frame, last_time = frame, t
            if rescue:
                validate_positions([row], positions, arena)
                rec = positions[0]
                x, y, source = rec["x_px"], rec["y_px"], rec["source"]
                cut = int(rec["break_before"])
            else:
                x, y = (row["x"], row["y"]) if row["quality_flag"] == "ok" else ("", "")
                source, cut = "tracker" if x and y else "unknown", None
            if (bool(x) != bool(y) or (x and not all(math.isfinite(float(v)) for v in (x, y)))
                    or (row["quality_flag"] == "ok" and source != "tracker")):
                raise ValueError(f"Invalid position at frame {frame}")
            values = None
            if j % every == 0:
                try:
                    shapes = shape_fields(row, box, blob, meta, axis, temporal, j)
                except (ValueError, cv2.error) as exc:
                    raise ValueError(f"{arena} frame {frame}: {exc}") from exc
                values = [arena, frame, t, pts, row.get("mode", "full"), row["quality_flag"],
                          row.get("reason"), float(x) if x else None, float(y) if y else None,
                          source, "ok" if x else "missing", cut, *shapes]
            yield (frame, t, pts), values


def build(db, args):
    tracked, meta = read_tracking(args.clip_dir)
    names = meta.get("arena_ids", ["L", "R"])
    selected = args.arena or names
    if (not names or len(set(names)) != len(names) or not set(selected) <= set(names)
            or len(set(selected)) != len(selected) or args.every < 1):
        raise ValueError("Select unique known arena IDs and a positive stride")
    animals = json.loads(args.animals.read_text(encoding="utf-8")) if args.animals else {}
    if (not isinstance(animals, dict) or not set(animals) <= set(names)
            or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in animals.values())
            or len(set(animals.values())) != len(animals)):
        raise ValueError("Use unique nonempty animal IDs keyed by known arena IDs")
    scale = meta.get("mm_per_px")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid scale")
    geometry_path = args.clip_dir / "geometry" / "arena_shapes.json"
    shapes = json.loads(geometry_path.read_text(encoding="utf-8")) if geometry_path.is_file() else None
    if shapes is not None and [s["id"] for s in shapes] != names:
        raise ValueError("Arena geometry IDs disagree with tracking")
    if (shapes and meta.get("parsed_geometry") and
            [s["ellipse"] for s in shapes] != meta["parsed_geometry"]):
        raise ValueError("Arena geometry disagrees with tracking")
    db.executescript(SCHEMA)
    info = {k: meta.get(k) for k in ("native_width", "native_height", "time_base", "fps",
            "mm_per_px", "nutus_version", "processing_version", "input_sha256", "sample_fps",
            "segmentation_profile", "position_rescue")}
    info.update(schema="nutus.reuse.v1", recording_id=meta.get("recording_id") or args.clip_dir.name,
                quick_mode=bool(meta.get("quick_mode")), every=args.every, centerline=args.centerline,
                opencv=cv2.__version__, arena_ids=selected)
    db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(info, allow_nan=False),))
    reference = None
    columns = list(db.execute("PRAGMA table_info(observations)"))
    insert = "INSERT INTO observations VALUES (" + ",".join("?" for _ in columns) + ")"
    for arena in selected:
        i = names.index(arena)
        geom = shapes[i] if shapes else None
        if geom is None and meta.get("parsed_geometry"):
            geom = {"ellipse": meta["parsed_geometry"][i]}
        db.execute("INSERT INTO arenas VALUES (?,?,?)",
                   (arena, animals.get(arena), json.dumps(geom, allow_nan=False) if geom else None))
        grid = hashlib.sha256()
        count = 0
        for clock, values in arena_rows(tracked, meta, i, arena, args.every, args.centerline):
            grid.update(repr(clock).encode("ascii"))
            count += 1
            if values is not None:
                db.execute(insert, values)
        stats = meta.get("measurements", [{}]*len(names))[i]
        expected = stats.get("frames", meta.get("frame_accounting", {}).get("frames_processed"))
        if (not count or (expected is not None and count != expected)
                or stats.get("arena", arena) != arena or reference not in (None, grid.digest())):
            raise ValueError(f"Incomplete or inconsistent tracking grid for {arena}")
        reference = grid.digest()


def export(args):
    out = args.out
    if out.exists():
        raise FileExistsError(f"Choose a new output path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        local = Path(folder)/"reuse.sqlite"
        try:
            with closing(sqlite3.connect(local)) as db, db:
                build(db, args)
        except (sqlite3.Error, cv2.error) as exc:
            raise ValueError(f"Export failed: {exc}") from exc
        os.link(local, out)
