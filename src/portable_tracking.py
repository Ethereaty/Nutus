"""General layouts and clocks around the original silhouette segmentation kernel."""
import csv
import json
import math
import sys
import time
import zlib
from contextlib import ExitStack

import cv2
import numpy as np

import kernel
from arena import detect, mask_for
from media import fingerprint, to_y10
from public_io import write_rows
from scaling import CONFIG, scaled_kernel
from spatial import body_lengths, centroid, estimate_background
from tracking import compute_moments, contact_fraction
from track_qc import apply, stable
from body_routing import BodyRouting, REFERENCE_LENGTH_PX

FRAME_FIELDS = "frame time_s pts x y area major minor angle wall_contact quality_flag reason mode".split()
MASK_FIELDS = "frame offset nbytes x0 y0 w h".split()
DEFAULT_FULL_MIN_PX = 192


def opening_samples(source, count=11):
    stride = max(1, round(float(source.fps or 25) / 4))
    samples = []
    for index, _, _, frame in source.iter_frames():
        if index % stride == 0:
            samples.append(to_y10(frame).copy())
        if len(samples) >= count:
            break
    if not samples:
        raise ValueError("Recording has no decodable frames. Check the file or the image sequence.")
    return samples


def supplied_geometry(path, width, height):
    ellipses = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ellipses, list) or not ellipses:
        raise ValueError("Geometry JSON must contain a list of [cx, cy, radius_x, radius_y] ellipses.")
    areas = []
    for index, ellipse in enumerate(ellipses, 1):
        if (np.shape(ellipse) != (4,) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in ellipse)
                or min(ellipse[2:]) <= 0):
            raise ValueError("Every ellipse needs four finite numbers with positive radii.")
        x, y, rx, ry = ellipse
        bbox = [max(0, math.floor(x-rx)), max(0, math.floor(y-ry)),
                min(width, math.ceil(x+rx)+1), min(height, math.ceil(y+ry)+1)]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3] or not (0 <= x < width and 0 <= y < height):
            raise ValueError("Each ellipse must have its center and a measurable area inside the image.")
        areas.append(dict(id=f"arena_{index:02}", ellipse=ellipse, bbox=bbox,
                          shape="ellipse", vertices=[], fit_residual_fraction=None))
    return areas


def setup(source, background_path, geometry, expect, confirmed=None, recording_background=None):
    samples = opening_samples(source) if confirmed is None or (background_path is None and recording_background is None) else []
    if background_path:
        background = np.load(background_path, allow_pickle=False)
        if (background.shape != (source.height, source.width) or background.dtype.kind not in "uif"
                or not np.isfinite(background).all() or np.min(background) < 0 or np.max(background) > 1023):
            raise ValueError("Supply a native-size 2-D NumPy .npy background in 0–1023 luma units, or omit --background.")
        background = np.rint(background).astype(np.uint16)
    else:
        background = recording_background
    if confirmed is not None:
        arenas = confirmed
    elif geometry:
        arenas = supplied_geometry(geometry, source.width, source.height)
    else:
        reference = background if background is not None else np.median(samples[::2], axis=0)
        arenas = detect(np.rint(reference / 4).clip(0, 255).astype(np.uint8), expect)
    if expect is not None and len(arenas) != expect:
        raise ValueError(f"Expected {expect} arenas; identified {len(arenas)}. Check view and --expected-arenas.")
    if background is None:
        background = estimate_background(samples, arenas, mask_for)
    return arenas, background, samples


def arena_crop(area, shape):
    x0, y0, x1, y1 = area["bbox"]
    mask = mask_for(shape, area)[y0:y1, x0:x1].copy()
    return x0, y0, x1, y1, mask


def write_tracking(source, target, arenas, background, samples, scale, body_mm, full_min,
                   confirmed=False, sample_fps=None, native_context=False, native_workers=1, expected_native_frames=None):
    cv2.setNumThreads(1)
    # The rough opening pass can propose a segmentation scale for small images.
    # It never supplies evidence for a mode decision.
    measured = (body_lengths(samples, background, arenas, mask_for)
                if not confirmed and body_mm is None and not source.legacy else [None]*len(arenas))
    geometry = [arena["ellipse"] for arena in arenas]
    state = []
    for arena, estimate in zip(arenas, measured, strict=True):
        declared = arena["body_length_mm"] if confirmed else body_mm
        route = BodyRouting(full_min, declared/scale if declared is not None else None)
        if sample_fps is not None:
            route.mode = "centroid"
        rough = estimate["length_px"] if estimate else None
        trial = min(1., rough/REFERENCE_LENGTH_PX) if rough is not None and math.isfinite(rough) and rough>0 else 1.
        factor = route.factor if route.manual else (1. if trial>=.8 else trial)
        x0, y0, x1, y1, mask = arena_crop(arena, background.shape)
        bg = background[y0:y1, x0:x1]
        cfg = scaled_kernel(1. if native_context else factor)
        center = np.subtract(arena["ellipse"][:2], [x0, y0])
        radii = arena["ellipse"][2:]
        if arena["shape"] == "polygon" or arena.get("vertices"):
            # Bound the exact foreground mask with an ellipse that contains its entire crop.
            center = np.array([(x1-x0)/2, (y1-y0)/2])
            radii = center * 2
        pool = [*center, *radii]
        state.append(dict(mask=mask, crop=(x0, y0, x1, y1), pool=pool, bg=bg,
                          config=cfg, route=route, trial_factor=factor, factor=factor, shape=arena["shape"],
                          previous=None, rows=[], usable=0))
    resolution = (source.width, source.height)
    with ExitStack() as stack:
        executor=None
        if native_context and native_workers>1:
            from concurrent.futures import ThreadPoolExecutor
            executor=stack.enter_context(ThreadPoolExecutor(max_workers=min(len(arenas),native_workers)))
        for index, animal in enumerate(state):
            stem = target / f"side_{index}"
            f = stack.enter_context(stem.with_name(stem.name + "_masks.csv").open("w", newline="", encoding="utf-8"))
            animal["masks"] = csv.writer(f)
            animal["masks"].writerow(MASK_FIELDS)
            animal["blob"] = stack.enter_context(stem.with_name(stem.name + "_masks.bin").open("wb"))
        origin = None
        next_slot = 0
        decoded_count=0
        started=time.perf_counter()
        for index, pts, seconds, decoded in source.iter_frames():
            decoded_count+=1
            if native_context and pts != index*1001:
                raise ValueError(f"Native context requires exact 1001-tick frame spacing; mismatch at frame {index}.")
            if sample_fps is not None:
                if origin is None:
                    origin = seconds
                slot = math.floor((seconds-origin)*sample_fps+1e-9)
                if slot < next_slot:
                    continue
                next_slot = slot+1
            if native_context and index%300==0:
                print(f'Native-context frame {index+1}/{expected_native_frames or "?"} ({time.perf_counter()-started:.1f} s)',file=sys.stderr,flush=True)
            raw = to_y10(decoded)
            pending={}
            if native_context and executor is not None:
                for i,animal in enumerate(state):
                    if animal['route'].mode=='full':
                        pending[i]=executor.submit(kernel.candidate,raw,background,geometry[i],animal['previous'],animal['config'])
            for i,animal in enumerate(state):
                route = animal["route"]
                mode = route.mode
                row = {k: "" for k in FRAME_FIELDS}
                row.update(frame=index, pts=pts, time_s=f"{seconds:.12f}", mode=mode,
                           wall_ellipse_fraction="",
                           quality_flag="missing", reason="no_detection")
                box = [index, "", "", "", "", "", ""]
                x0, y0, x1, y1 = animal["crop"]
                gray = raw[y0:y1, x0:x1]
                if mode == "refused":
                    row.update(quality_flag="refused", reason="body_size_unresolved")
                elif mode == "centroid":
                    cx, cy, quality = centroid(gray, animal["bg"], animal["mask"],
                                               route.length, animal["previous"])
                    animal["previous"] = (cx, cy) if cx is not None else None
                    if cx is not None:
                        row.update(x=f"{cx+x0:.6f}", y=f"{cy+y0:.6f}", quality_flag="ok", reason="")
                        animal["usable"] += 1
                    else:
                        row["reason"] = str(quality)
                else:
                    if native_context:
                        # Whole native context lets the kernel distinguish a real
                        # contour from an artificial cut at the nominal rim.
                        result=(pending[i].result() if i in pending else
                                kernel.candidate(raw,background,geometry[i],animal["previous"],animal["config"]))
                    else:
                        masked=np.where(animal["mask"],gray,animal["bg"])
                        result=kernel.candidate(masked,animal["bg"],animal["pool"],animal["previous"],animal["config"])
                    found, animal["previous"], flag, reason = result
                    row.update(quality_flag=flag or "missing", reason=reason or "")
                    if found is not None:
                        x, y, mask = found
                        h, w = mask.shape
                        mask = np.asarray(mask, dtype=np.uint8)
                        if native_context:
                            gx,gy=x,y
                            local_pool=geometry[i]
                        else:
                            mask=mask & animal["mask"][y:y+h,x:x+w]
                            gx,gy=x+x0,y+y0
                            local_pool=animal["pool"]
                        stats = compute_moments(mask,gx,gy)
                        if stats:
                            packed = zlib.compress(np.packbits(mask.ravel()).tobytes(), 9)
                            box = [index, animal["blob"].tell(), len(packed), gx,gy,w,h]
                            animal["blob"].write(packed)
                            row.update({k: f"{stats[k]:.6f}" for k in ("x","y","major","minor","angle")})
                            row["area"] = stats["area"]
                            band = CONFIG["runner"]["contact_band_px"] * (1. if native_context else animal["factor"])
                            wall = (contact_fraction(mask,x if not native_context else gx,y if not native_context else gy,local_pool,band)
                                    if animal["shape"]!="polygon" else None)
                            if wall is not None:
                                row["wall_ellipse_fraction"] = f"{wall:.6f}"
                    if row["quality_flag"] == "ok" and not box[2]:
                        row.update(quality_flag="missing", reason="invalid_mask_moments")
                animal["masks"].writerow(box)
                history = animal["rows"]
                if not confirmed and mode=="full" and history:
                    prior = history[-1]
                    neighbor = history[-2] if len(history)>1 else None
                    qualified = prior["quality_flag"]=="ok" and (stable(prior,neighbor) or stable(prior,row))
                    if route.observe(prior,index+1,seconds,qualified):
                        animal["factor"] = route.factor
                        animal["config"] = scaled_kernel(route.factor)
                        if route.mode=="centroid":
                            animal["previous"] = ((float(row["x"])-x0,float(row["y"])-y0)
                                                  if row["x"] and row["y"] else None)
                history.append(row)
    if native_context and expected_native_frames is not None and decoded_count!=expected_native_frames:
        raise ValueError(f'Expected {expected_native_frames} native frames; decoded {decoded_count}.')
    if not decoded_count:
        raise ValueError('No decoded frames in tracking input.')
    metadata = []
    for index, (arena, animal) in enumerate(zip(arenas, state, strict=True)):
        rows = animal["rows"]
        route = animal["route"]
        full = [row for row in rows if row["mode"]=="full"]
        if full:
            apply(full)
        tail = [row for row in rows if row["mode"]=="centroid"]
        if tail:
            consecutive = longest = 0
            for row in tail:
                consecutive = consecutive+1 if row["quality_flag"]=="ok" else 0
                longest = max(longest,consecutive)
            if len(tail)>=5 and (longest<5 or animal["usable"]<math.ceil(len(tail)*.20)):
                if not confirmed or sample_fps is not None:
                    route.mode = "refused"
                for row in tail:
                    row.update(mode=route.mode,quality_flag="refused",
                               reason="insufficient_centroid_coverage",x="",y="")
        for row in rows:
            mode = row["mode"]
            row["morphology_status"] = ("unavailable: quick_mode" if sample_fps is not None
                                        else "unavailable: low_resolution" if mode=="centroid"
                                        else "unavailable: detection_failed" if mode=="refused"
                                        else "available" if row["quality_flag"]=="ok" else "unavailable: tracking_quality")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        write_rows(target / f"side_{index}_frames.csv", fields, rows)
        event = route.decision
        if route.manual and route.mode!="full":
            event = dict(frame=0,time_s=0,mode="centroid",evidence="manual_mm",median_major_px=route.length)
        elif event is not None:
            frame = event["frame"]
            event = dict(event,time_s=float(rows[frame]["time_s"]) if frame<len(rows) else None)
        metadata.append(dict(arena=arena["id"], mode=rows[-1]["mode"], body_length_px=route.length,
                             body_length_estimate=route.evidence(), usable=sum(r["quality_flag"]=="ok" for r in rows),
                             frames=len(rows), mode_reason=("insufficient_centroid_coverage"
                                                            if rows[-1]["mode"]=="refused" else
                                                            "quick_mode" if sample_fps is not None else route.evidence()["status"]),
                             mode_change=event, full_prefix_frames=len(full), trial_scale_factor=animal["trial_factor"],
                             scale_factor=1. if native_context else route.factor,
                             body_size_factor=route.factor,
                             morphology_status=rows[-1]["morphology_status"]))
    quick = {"quick_mode": True, "sample_fps": sample_fps} if sample_fps is not None else {}
    return dict(native_width=resolution[0], native_height=resolution[1], time_base=str(source.time_base),
                fps=float(source.fps) if source.fps else None, reference_clock=native_context, arena_ids=[a["id"] for a in arenas],
                parsed_geometry=geometry, measurements=metadata, input_sha256={"video":fingerprint(source.path)},
                processing_version="tracker-0.2-context" if native_context else "tracker-0.2", mm_per_px=scale,
                segmentation_profile="native-context" if native_context else "portable",
                decode_backend="videotoolbox" if getattr(source,"videotoolbox",False) else "software", **quick)
