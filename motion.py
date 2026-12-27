"""Portable single-animal-per-pool measurement and discovery-batch reproduction."""
import argparse
import av
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
import numpy as np
import legacy_extractor as legacy
from files import new_output, sha256
from public_io import arena_index, clip_id, clocks_from, geometry_file, read_tracking, safe_name
from public_measurement import STUDY_CULTURES, descriptive, domain, portable_export, position_window


def load(name):
    return json.loads((BASE / "models" / name).read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def output(path, value):
    content = json.dumps(clean(value), allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    with new_output(path) as file:
        file.write(content.encode("utf-8"))


def read_rings(files, ellipses):
    if files is None:
        return [None, None]
    rings = []
    for file, (cx, cy, rx, ry) in zip(files, ellipses, strict=True):
        radius = math.ceil(max(rx, ry)) + 40
        with np.load(file, allow_pickle=False) as archive:
            band = archive["ringband"]
        if (band.shape != (2*radius + 1, 2*radius + 1) or not np.isin(band, [0,1]).all()
                or not band.any() or band.all()):
            raise ValueError("ringband dimensions disagree with ellipse")
        rings.append((round(cx)-radius, round(cy)-radius, band.astype(bool)))
    return rings


def reference_track(a, tracked, video_hash=None):
    from tracking import process
    from bend import unpack
    from track_qc import apply, fraction
    ellipses = json.loads(a.geometry.read_text())
    if (np.shape(ellipses) != (2, 4) or not np.isfinite(ellipses).all()
            or np.min(np.asarray(ellipses)[:, 2:]) <= 0 or ellipses[0][0] >= ellipses[1][0]):
        raise ValueError("supply two finite ellipses, left then right")
    rings = read_rings(a.rings, ellipses)
    import av
    with av.open(str(a.video)) as movie:
        if len(movie.streams.video) != 1: raise ValueError("expected one video stream")
        stream = movie.streams.video[0]
        first = next(movie.decode(stream))
        if first.pts != 0 or np.load(a.background, mmap_mode="r", allow_pickle=False).shape != (first.height, first.width):
            raise ValueError("expected zero origin PTS and a native-resolution background")
    meta = {}
    process(a.video, a.background, a.geometry, tracked, meta)
    for side, ring in enumerate(rings):
        stem = f"side_{side}"
        file = tracked / (stem + "_frames.csv")
        rows = apply(legacy.read_csv(file))
        boxes = legacy.read_csv(tracked / (stem + "_masks.csv"))
        with (tracked / (stem + "_masks.bin")).open("rb") as blob:
            for index, (row, box) in enumerate(zip(rows, boxes, strict=True)):
                if int(row["frame"]) != index or int(box["frame"]) != index or int(row["pts"]) != index * 1001:
                    raise ValueError("frame index/PTS mismatch")
                row["wall_ellipse_fraction"] = row["wall_contact"]
                row["mode"] = "full"
                row["morphology_status"] = "available_on_valid_frames"
                row["wall_contact"] = ""
                if int(box["nbytes"] or 0):
                    mask = unpack(box, blob)
                    if mask.sum() != int(row["area"]):
                        raise ValueError("packed mask did not round-trip")
                    if ring is not None:
                        row["wall_contact"] = f"{fraction(ring,int(box['x0']),int(box['y0']),mask):.6f}"
        with file.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    names = ["arena_01", "arena_02"]
    meta.update(processing_version="tracker-0.2", parsed_geometry=ellipses,
                arena_ids=names, side_map=dict(zip(("0","1"), names)),
                reference_clock=True, fps=30000/1001, calibrated_optical_wall=a.rings is not None)
    meta["input_sha256"] = {"video":video_hash or sha256(a.video), "background":sha256(a.background),
                            "geometry":sha256(a.geometry), "rings":[sha256(f) for f in a.rings or []]}
    meta["measurements"] = [dict(arena=name, mode="full", body_length_px=None, scale_factor=1,
                                 morphology_status="available_on_valid_frames") for name in names]
    return meta


def track(a, *, source=None):
    from calibration import load_scale
    from media import VideoSource
    from portable_tracking import setup, supplied_geometry, write_tracking
    from body_routing import BodyRouting, scale_factor
    from confirmed_arenas import read_arenas
    from copy import copy
    import shutil
    if source is None:
        source = VideoSource(a.video,a.sequence_fps,videotoolbox=getattr(a,"videotoolbox",False))
    profile=getattr(a,"tracking_profile","auto")
    bg_mode=getattr(a,"background_mode","standard")
    if profile!="auto" and a.portable:
        raise ValueError("Use --tracking-profile or legacy --portable, not both.")
    if bg_mode=="recording-q80" and a.background:
        raise ValueError("Choose an aligned --background or --background-mode recording-q80, not both.")
    if bg_mode=="recording-q80" and (not a.arenas or a.rings or a.sample_fps is not None):
        raise ValueError("recording-q80 requires confirmed arenas and full-rate tracking, without --rings.")
    sample_fps = getattr(a,"sample_fps",None)
    if sample_fps is not None and (not a.arenas or a.rings or a.position_rescue):
        raise ValueError("--sample-fps requires confirmed --arenas and supports positions only. Omit --rings and --position-rescue.")
    if sample_fps is not None and sample_fps > float(source.fps or 240):
        raise ValueError("--sample-fps must not exceed the source frame rate, or 240 when it is unknown.")
    if sample_fps is not None:
        print("Warning: Quick position sampling can follow the arena rim or lose brief movements. Use full-rate tracking for quantitative analysis.",file=sys.stderr)
    confirmed = None
    if a.arenas:
        if a.body_length_mm is not None:
            raise ValueError("Update the confirmed body length in arenas.json. --body-length-mm is for explicit legacy or experimental use.")
        confirmed, recorded_scale, source_hash = read_arenas(a.arenas, source, a.expected_arenas)
        scale = load_scale(a.calibration, a.mm_per_px if a.mm_per_px is not None else recorded_scale)
        if recorded_scale is not None and abs(scale / recorded_scale - 1) > .02 + 1e-12:
            raise ValueError("The supplied scale differs from the arena confirmation by more than 2%. Confirm again at the intended scale.")
    else:
        if not a.geometry and not a.auto_arena:
            raise ValueError("Run motion.py confirm first, then pass --arenas arenas.json. --auto-arena is experimental and unvalidated.")
        scale = load_scale(a.calibration, a.mm_per_px, required=a.body_length_mm is not None or a.position_rescue)
        if a.auto_arena:
            print("Warning: --auto-arena is experimental and unvalidated.",file=sys.stderr)
    a.out = a.out or Path(safe_name(a.video.stem))
    if a.out.exists():
        raise FileExistsError(f"Output {a.out} already exists. Use a fresh --out directory.")
    if a.video.is_dir() and a.out.resolve().is_relative_to(a.video.resolve()):
        raise ValueError("Choose an output directory outside the input image sequence.")
    # Subject length selects output capability; it is not the optics scale.
    # The full-frame profile preserves observed near-rim contrast and applies
    # the native kernel at its reference pixel geometry. Portable layouts
    # retain their previous body-scaled, explicitly cropped implementation.
    ready=(confirmed is not None and source.legacy and (source.width,source.height)==(7680,4320)
           and sample_fps is None and all(area["shape"] in ("circle","ellipse") and not area.get("vertices")
                                          and area["body_length_mm"]/scale>=a.full_min_px for area in confirmed))
    near_ref_scale=(scale is not None and 78 <= 1/scale <= 93)
    use_native=(ready and a.rings is None and not a.portable
                and (profile=="native-context" or (profile=="auto" and near_ref_scale)))
    if profile=="native-context" and not use_native:
        raise ValueError("native-context needs confirmed circular/elliptical arenas and native full-rate 7680x4320 HEVC; omit --rings.")
    if source.videotoolbox and not use_native:
        raise ValueError("--videotoolbox requires native-context tracking on supported Apple hardware.")
    bg_receipt=None
    bg_image=None
    if bg_mode=="recording-q80":
        if not use_native:
            raise ValueError("recording-q80 is supported in the native-context profile only.")
        from recording_background import recording_q80
        bg_image,bg_receipt=recording_q80(source)
    if use_native:
        import av
        with av.open(str(a.video)) as probe:
            native_frame_count=int(probe.streams.video[0].frames or 0) or None
    else:
        native_frame_count=None
    reference = (source.legacy and a.geometry and a.background and a.body_length_mm is None
                 and not a.portable and a.full_min_px == 192 and sample_fps is None)
    confirmed_reference = (not use_native and profile=="auto" and confirmed is not None and source.legacy and a.background and not a.portable and sample_fps is None
        and len(confirmed)==2 and all(x["shape"] in ("circle","ellipse") for x in confirmed)
        and confirmed[0]["ellipse"][0]<confirmed[1]["ellipse"][0]
        and all(x["body_length_mm"]/scale>=a.full_min_px and scale_factor(x["body_length_mm"]/scale)==1.
                for x in confirmed))
    auto_reference = (a.auto_arena and source.legacy and (source.width, source.height)==(7680,4320)
                      and not a.portable and a.body_length_mm is None)
    if a.rings and (profile!="auto" or not (reference or confirmed_reference)):
        raise ValueError("--rings requires original-format video, two ellipses, aligned background and default body scaling.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp) / a.out.name
        tracked = stage / "tracker"
        tracked.mkdir(parents=True)
        if confirmed_reference:
            areas = confirmed
            prepared = copy(a)
            prepared.geometry = Path(tmp)/"confirmed-ellipses.json"
            prepared.geometry.write_text(json.dumps([x["ellipse"] for x in areas]),encoding="utf-8")
            metadata = reference_track(prepared, tracked, source_hash)
            names=[x["id"] for x in areas]
            metadata.update(arena_ids=names,side_map=dict(zip(("0","1"),names)))
            for item,area in zip(metadata["measurements"],areas,strict=True):
                item.update(arena=area["id"],body_length_px=area["body_length_mm"]/scale)
        elif reference and profile=="auto":
            areas = supplied_geometry(a.geometry, source.width, source.height)
            if len(areas) != 2 or a.expected_arenas not in (None,2):
                raise ValueError("Reference tracking requires two ellipses. Use --portable for other layouts.")
            metadata = reference_track(a, tracked)
        else:
            areas, background, samples = setup(source, a.background, a.geometry, a.expected_arenas, confirmed=confirmed, recording_background=bg_image)
            ordered_pair = (len(areas)==2 and all(item["shape"] in ("circle","ellipse") for item in areas)
                            and areas[0]["bbox"][2]<=source.width//2<=areas[1]["bbox"][0])
            metadata = None
            if auto_reference and ordered_pair and profile=="auto":
                prepared = copy(a)
                prepared.geometry = Path(tmp)/"auto-ellipses.json"
                prepared.geometry.write_text(json.dumps([item["ellipse"] for item in areas]),encoding="utf-8")
                prepared.background = Path(tmp)/"native-background.npy"
                np.save(prepared.background,background)
                metadata = reference_track(prepared,tracked)
                measurements = []
                fallback = False
                for index, item in enumerate(metadata["measurements"]):
                    evidence = BodyRouting(a.full_min_px)
                    frames = legacy.read_csv(tracked/f"side_{index}_frames.csv")
                    for j,(frame,nxt) in enumerate(zip(frames,frames[1:])):
                        evidence.observe(frame,j+1,float(nxt["time_s"]),frame["quality_flag"]=="ok")
                        if evidence.decision:
                            break
                    fallback |= evidence.mode!="full" or evidence.factor!=1.
                    measurements.append(dict(item, body_length_px=evidence.length,
                                             mode_reason=evidence.evidence()["status"],
                                             body_length_estimate=evidence.evidence(), frames=len(frames),
                                             full_prefix_frames=len(frames)))
                metadata["measurements"] = measurements
                if fallback:
                    # The portable adaptive pass starts from native-mask routing evidence.
                    shutil.rmtree(tracked)
                    tracked.mkdir()
                    metadata = None
            if metadata is None:
                metadata = write_tracking(source, tracked, areas, background, samples, scale,
                                          a.body_length_mm, a.full_min_px, confirmed=confirmed is not None,
                                          sample_fps=sample_fps,native_context=use_native,native_workers=getattr(a,"arena_workers",1),
                                          expected_native_frames=native_frame_count)
        if confirmed is not None:
            if metadata["input_sha256"]["video"] != source_hash:
                raise ValueError("Recording changed during tracking.")
            metadata["input_sha256"]["confirmed_arenas"] = sha256(a.arenas)
            _confirmed_length_warnings(tracked,metadata,areas)
        from nutus import __version__
        metadata["nutus_version"] = __version__
        if a.background and "background" not in metadata["input_sha256"]:
            metadata["input_sha256"]["background"] = sha256(a.background)
        if a.calibration:
            metadata["input_sha256"]["calibration"] = sha256(a.calibration)
        if metadata.get("reference_clock") and len(areas)==2:
            metadata["original_halves"] = areas[0]["bbox"][2]<=source.width//2<=areas[1]["bbox"][0]
        metadata.update(arena_input="confirmed" if confirmed is not None else
                        "experimental_auto" if a.auto_arena else "legacy_manual")
        metadata.update(sequence_fps=a.sequence_fps, recording_id=safe_name(a.video.stem),
                        source_filename=a.video.name, mm_per_px=scale,
                        background_method="recording_q80" if bg_receipt else "supplied" if a.background else "masked_temporal_median")
        if bg_receipt:
            metadata["background_recipe"]=bg_receipt
        if not a.background:
            warning = ("A recording-derived background can hide stationary animals or animals against the rim. "
                       "Record and supply an aligned empty-arena background for these experiments.")
            metadata.setdefault("warnings", []).append(warning)
            print("Warning: "+warning,file=sys.stderr)
        geo = stage / "geometry"
        geo.mkdir()
        output(geo/"arenas.json", metadata["parsed_geometry"])
        output(geo/"arena_shapes.json", areas)
        if a.position_rescue:
            from position_rescue import run as rescue
            rescue(source, tracked, areas, metadata, scale)
        portable_export(stage, tracked, metadata["recording_id"], metadata, scale)
        elapsed = metadata.pop("elapsed_decode_process_s",None)
        if elapsed is not None:
            print(f"Tracking compute time: {elapsed:.2f} s",file=sys.stderr)
        output(tracked/"metadata.json", metadata)
        stage.rename(a.out)
    print(a.out)


def _confirmed_length_warnings(tracked,metadata,areas):
    for index,(animal,area) in enumerate(zip(metadata["measurements"],areas,strict=True)):
        animal["body_length_confirmation"]=area["body_length_method"]
        if not metadata.get("quick_mode"):
            animal["mode_reason"]="confirmed_body_length"
        if animal["mode"]!="full":
            continue
        streak=longest=0
        for row in legacy.read_csv(tracked/f"side_{index}_frames.csv"):
            small=(row["quality_flag"]=="ok" and row["major"] and
                   float(row["major"])<.65*animal["body_length_px"])
            streak=streak+1 if small else 0
            longest=max(longest,streak)
        if longest>=30:
            warning=(f"{animal['arena']}: {longest} consecutive qualified masks have a major axis "
                     "shorter than 65% of the confirmed body length. Inspect the recording and confirmation.")
            animal["warnings"]=[warning]
            print("Warning: "+warning,file=sys.stderr)


def centerlines(a):
    from centerlines import sequence
    legacy.read_native.cache_clear()
    _, meta = read_tracking(a.clips/a.clip)
    names = meta.get("arena_ids", ["L","R"])
    index = arena_index(a.side, names)
    arena = names[index]
    mode = meta.get("measurements", [{"mode":"full"}]*len(names))[index]["mode"]
    if mode != "full" and not meta.get("measurements", [{}]*len(names))[index].get("full_prefix_frames"):
        status = ("unavailable: quick_mode" if meta.get("quick_mode")
                  else "unavailable: low_resolution" if mode=="centroid"
                  else "unavailable: detection_failed")
        result = dict(clip=a.clip, arena=arena, mode=mode,
                      status=status)
    else:
        frames, boxes, _, blob = legacy.read_native(a.clips, a.clip, arena)
        result = sequence(frames, boxes, blob)
        result.update(clip=a.clip, arena=arena, mode=mode, measures=result["measures"][:, :3])
    with new_output(a.out) as f:
        np.savez_compressed(f, **result)


def compute_window(a):
    from bend import window_geometry_cache
    if not getattr(a, "source_verified", False):
        legacy.read_native.cache_clear()
    with window_geometry_cache():
        return _compute_window(a)


def _compute_window(a):
    from fit_activity import predict as local_score
    from window_features import extract
    from silhouette import features as arc_features
    from postures import curl, predict
    from pair_qc import score_pair
    from score_fixed import score
    from calibration import load_scale
    from media import VideoSource, fingerprint, sample_clock
    from nutus import __version__

    tracked, meta = read_tracking(a.clips/a.clip)
    if meta.get("quick_mode"):
        raise ValueError("Behavior windows require full-rate tracking. Re-run without --sample-fps.")
    names = meta.get("arena_ids", ["L","R"])
    index = arena_index(a.side, names)
    a.side = names[index]
    reference = meta.get("reference_clock", tracked.name == "c14")
    sequence_fps = a.sequence_fps or meta.get("sequence_fps")
    source = VideoSource(a.video, sequence_fps)
    hashes = meta.get("input_sha256", {})
    if "video" in hashes and not getattr(a, "source_verified", False) and fingerprint(a.video) != hashes["video"]:
        raise ValueError("Use the same video or image sequence supplied to track.")
    if (source.width, source.height) != (meta["native_width"], meta["native_height"]):
        raise ValueError("Source dimensions differ from the tracking input.")
    if meta.get("parsed_geometry") != json.loads(geometry_file(a.clips/a.clip,a.clip).read_text(encoding="utf-8")):
        raise ValueError("Arena geometry differs from the tracking record.")
    if source.codec == "image_sequence" and meta.get("sequence_fps"):
        from fractions import Fraction
        if source.fps != Fraction(str(meta["sequence_fps"])):
            raise ValueError("Image sequence rate differs from tracking.")
    manual = a.mm_per_px if a.mm_per_px is not None else meta.get("mm_per_px")
    a.mm_per_px = load_scale(a.calibration, manual)
    tracked_scale = meta.get("mm_per_px")
    if tracked_scale is not None and abs(a.mm_per_px / tracked_scale - 1) > .02 + 1e-12:
        raise ValueError("Window scale differs from tracking by more than 2%. Re-track with the intended calibration.")
    frames, _, _, _ = legacy.read_native(a.clips, a.clip, a.side)
    times = [float(frame["time_s"]) for frame in frames]
    end, ids = sample_clock(times, a.first, a.window_seconds, 15, reference)
    animal = meta.get("measurements", [{}]*len(names))[index]
    window_modes = {frame.get("mode","full") for frame in frames[a.first:end]}
    mode = window_modes.pop() if len(window_modes)==1 else "mixed"
    row = dict(J1=f"{a.clip}-{a.side}-{a.first}", clip=a.clip, source=a.video.name,
               group=a.group, side=a.side, first_frame=a.first, frame=ids[7], last_frame=end-1,
               mm_per_px=a.mm_per_px, _sample_indices=ids, _reference_clock=reference,
               _sequence_fps=sequence_fps)
    row_public = {k:v for k,v in row.items() if not k.startswith("_") and k!="side"}
    row_public["arena"] = a.side
    row_public.update(nutus_version=__version__, sample_frames=ids, sample_times_s=[times[j] for j in ids],
                      requested_duration_s=a.window_seconds, tracking_mm_per_px=tracked_scale,
                      video_sha256=hashes.get("video"), tracker_version=meta.get("nutus_version"))
    scope = domain(dict(meta,reference_clock=reference, arena_ids=names), a.side, a.culture_group, a.study_culture)
    typical = a.body_length_mm/a.mm_per_px if a.body_length_mm else animal.get("body_length_px")
    if a.low_net_body_lengths is not None and not typical:
        raise ValueError("Body-normalized net displacement needs --body-length-mm or a measured body length.")
    limit = a.low_net_body_lengths*typical*a.mm_per_px if a.low_net_body_lengths is not None else a.low_net_mm
    position_path = tracked/f"side_{index}_positions.csv"
    if meta.get("position_rescue", {}).get("enabled") and not position_path.is_file():
        raise ValueError("Expected saved position records are missing.")
    if mode != "full":
        status = {"centroid":"unavailable: low_resolution", "mixed":"unavailable: mode_transition",
                  "refused":"unavailable: detection_failed"}[mode]
        result = dict(window=row_public, mode=mode, morphology_status=status, behavior_status=status, **scope)
        if mode=="centroid":
            result["position"] = position_window(a.video,row,frames,meta,typical,position_path)
        return result
    clocks = clocks_from(a.clocks, names)
    base = clocks.get((a.group, a.side))
    if a.other_postures and base is None:
        raise ValueError("--other-postures needs the source animal's baseline clock")
    if base:
        directory, info = read_tracking(a.clips / base["clip"])
        if a.side not in info.get("arena_ids", ["L","R"]) or info.get("quick_mode"):
            raise ValueError("Baseline must use the same arena ID and full-rate tracking.")
        if info.get("mm_per_px") and abs(info["mm_per_px"]/a.mm_per_px - 1) > .02+1e-12:
            raise ValueError("Baseline and window calibration differ by more than 2%.")
        base["_reference_clock"] = info.get("reference_clock", directory.name == "c14")
        baseline_frames = legacy.read_native(a.clips, base["clip"], a.side)[0]
        if int(base["high_or_later_frame"]) >= len(baseline_frames):
            raise ValueError("Baseline release frame is outside the tracked recording.")
    # Only the window feature pass consumes these small native gray crops.
    row["_gray_crops"] = {}
    old = legacy.measure(row, clocks, a.clips, a.video.parent, a.mm_per_px, load("feature_rules.json"))
    values = extract(row, a.clips, a.video)
    row.pop("_gray_crops", None)
    paired = score_pair({**row, **values}, values, load("curl_pair.json"), score)
    local = {}
    for name, model in load("local_motion.json").items():
        fields = model["features"]
        low = old.get("centroid_net_mm")
        if low is None or not np.isfinite(low) or low > limit:
            local[name] = {"score": None, "status": "outside_low_displacement_or_missing"}
        elif any(old.get(k) is None or not np.isfinite(old[k]) for k in fields):
            local[name] = {"score": None, "status": "missing_features"}
        else:
            local[name] = {"score": float(local_score(model,[old])[0]), "status": "scored"}
    fixed = arc_features(row, a.clips)
    rule = load("contraction.json")
    drop, rise = old.get(rule["feature"]), old.get("ratio_rise_sync_points")
    result = {"window":row_public, "c17_features":{k:old.get(k) for k in load("local_motion.json")["augmented"]["features"]},
              "local_activity":local, "curl_ABC_ABCD":paired, "features_T1":values,
              "curl_C24":curl(fixed,load("curl_silhouette.json")), "curl_C24_inputs":fixed,
              "contraction":None if drop is None or rise is None or not np.isfinite([drop,rise]).all() else bool(drop>=rule["cut"] and rise>=rule["ratio_rise_min_points"])}
    clock_usable = base is not None
    baseline = {
        "clip": base["clip"] if base else None,
        "wall_n": old["baseline_wall_n"], "off_wall_n": old["baseline_off_wall_n"],
        "release_status": base["status"] if base else None,
        "first_eligible_frame": int(base["high_or_later_frame"]) if base else None,
    }
    other = {name: dict(probability=None, decision="不可判", status="缺同虫可用基线时钟")
             for name in ("overlap", "sideStand")}
    other["writhing"] = dict(probability=None, decision="不可判", status="未建立")
    if clock_usable and old.get("a_median") is None:
        for name in ("overlap", "sideStand"):
            other[name]["status"] = "insufficient_matched_baseline"
    elif clock_usable:
        from extract_c20 import window
        from baseline_tracks import relative_tracks
        from baseline_geometry import reference_points, relative_geometry
        extra = window(row, a.clips, a.video)
        relative = relative_tracks(row, clocks, a.clips)
        geo = relative_geometry(row, base, reference_points(base, a.clips), a.clips)
        other = predict(old|extra|relative|geo, load("other_postures.json"))["labels"]
    if not scope["sideStand_eligible"]:
        other["sideStand"] = dict(probability=None, decision="undetermined",
                                 status="unsupported_for_declared_culture")
    result["other_postures"] = other
    contraction = result["contraction"]
    result["behaviors"] = {
        "localMotion": {"models": local, "range": f"net displacement <= {limit:g} mm"},
        "curl": result["curl_C24"],
        "contraction": {"decision": ("是" if contraction else "否") if contraction is not None else "不可判",
                        "status": "固定规则" if contraction is not None else "特征缺测"},
        "overlap": other["overlap"], "sideStand": other["sideStand"], "writhing": other["writhing"],
    }
    result.update(mode=mode, morphology_status="available_on_valid_frames")
    if position_path.exists():
        result["rescued_position"] = position_window(a.video,row,frames,meta,typical,position_path)
    # Translate internal labels only. User metadata may itself be a dictionary key or label.
    result = descriptive(result)
    result.update(scope, window=row_public, baseline=baseline)
    if a.cutpoints:
        from public_cutpoints import apply_cuts
        result["recalibrated_decisions"] = apply_cuts(result, a.cutpoints)
    return result


def reproduction():
    from discovery_cv import fit_task
    from auc_activity import paired_auc
    from fit_activity import export_model, predict
    folder = BASE / "examples" / "discovery"
    activity = legacy.read_csv(folder / "activity_oof.csv")
    training = legacy.read_csv(folder / "activity_training.csv")
    models = load("local_motion.json")
    by_id = {r["J1"]:r for r in activity}
    if len(activity) != 41 or len(by_id) != 41 or {r['J1'] for r in training} != set(by_id) or len(training) != 41:
        raise ValueError("incomplete discovery local-activity reference")
    for row in training:
        for k in models["augmented"]["features"]: row[k]=float(row[k])
    for row in activity:
        row['N']=int(row['N'])
        for k in ('centroid_probability','augmented_probability','neighborhood_score'): row[k]=float(row[k])
    for name, model in models.items():
        columns = model["features"]
        for g in {r["group"] for r in training}:
            fitted = export_model([r for r in training if r["group"]!=g], columns)
            held = [r for r in training if r["group"]==g]
            np.testing.assert_allclose(predict(fitted,held), [by_id[r['J1']][name+'_probability'] for r in held], rtol=0,atol=1e-9)
        fitted = export_model(training, columns)
        np.testing.assert_allclose(predict(fitted,training),predict(model,training),rtol=0,atol=1e-9)
    reference = legacy.read_csv(folder/"curl_features.csv")
    for row in reference:
        for k in set(row)-{'J1','animal','group','curl_一致'}: row[k]=float(row[k]) if row[k] else np.nan
    if len(reference)!=95 or len({r["J1"] for r in reference})!=95:
        raise ValueError("incomplete discovery curl reference")
    summary, _, _, _ = fit_task(reference,"curl","一致")
    from axis_report import report
    return {"centerlines":report(folder), "local_activity":paired_auc(activity), "contour_minus_frame_difference":paired_auc([
        dict(r,centroid_probability=r['neighborhood_score']) for r in activity]),
        "local_activity_denominators":dict(windows=len(activity),animals=len({r['animal'] for r in activity}),groups=len({r['group'] for r in activity})),
        "curl_nested_group_cv":[r for r in summary if r['model'] in ('ABC','ABCD','Δ','Δ全列')]}


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("provide a finite number greater than zero")
    return value


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("provide a positive whole number")
    return value


def add_scale(parser):
    parser.add_argument("--calibration", type=Path, help="Calibration JSON created by calibrate")
    parser.add_argument("--mm-per-px", type=positive, help="Manual millimeters per pixel")


def add_track(parser):
    parser.add_argument("--video", required=True, type=Path, help="Video or image sequence directory")
    parser.add_argument("--sequence-fps", help="Exact sequence frame rate such as 25 or 30000/1001")
    parser.add_argument("--background", type=Path, help="Aligned native-size .npy background")
    parser.add_argument("--background-mode",choices=("standard","recording-q80"),default="standard",
                        help="Opt into a seven-frame native recording background; can absorb stationary animals")
    parser.add_argument("--tracking-profile",choices=("auto","portable","native-context"),default="auto",
                        help="Native context preserves rim imagery for a confirmed 8K reference-optics setup")
    parser.add_argument("--videotoolbox",action="store_true",help="Opt in to strict Apple hardware video decoding")
    parser.add_argument("--arena-workers",type=positive_int,default=1,help="Independent arena tracking workers for native-context (default 1)")
    arena_input=parser.add_mutually_exclusive_group()
    arena_input.add_argument("--arenas",type=Path,help="Confirmed arenas.json from the offline editor")
    arena_input.add_argument("--geometry",type=Path,help="Legacy manual ellipse input for direct reproduction")
    arena_input.add_argument("--auto-arena",action="store_true",help="Experimental unvalidated automatic input")
    parser.add_argument("--expected-arenas", type=positive_int, help="Reject unless the number of arenas matches")
    parser.add_argument("--out", type=Path, help="New output directory. Defaults to sanitized input name.")
    parser.add_argument("--rings", nargs=2, type=Path, metavar=("LEFT","RIGHT"), help="Optical wall ringband NPZ files for the two reference arenas")
    parser.add_argument("--position-rescue", action="store_true", help="Add a separate supplemental position trace and continuity flags")
    parser.add_argument("--portable", action="store_true", help="Use general tracking even for a reference-format video")
    parser.add_argument("--body-length-mm", type=positive, help="Typical body length for legacy or experimental input. For --arenas, confirm the value in the editor.")
    parser.add_argument("--full-min-px", type=positive, default=192, help="Minimum body length for the full tracking mode in pixels (default: 192)")
    parser.add_argument("--sample-fps", type=positive, help="Quick mode for sampled positions only. Omit for analysis at the original frame rate.")
    add_scale(parser)


def add_window(parser):
    parser.add_argument("--video", required=True, type=Path, help="Original recording or image sequence used by track")
    parser.add_argument("--sequence-fps",help="Frame rate of an image sequence, for example 25 or 30000/1001")
    parser.add_argument("--first", required=True, type=int, help="Zero-based starting frame")
    parser.add_argument("--window-seconds", type=positive, default=2.97,help="Window duration in seconds (default: 2.97)")
    parser.add_argument("--clocks", type=Path,help="Optional phase and baseline alignment CSV")
    parser.add_argument("--group", default="group1",help="Group identifier used to look up matching clocks")
    parser.add_argument("--culture-group",help="Original taxonomic or culture label, retained verbatim")
    parser.add_argument("--study-culture",choices=STUDY_CULTURES,
                        help="Only for the actual study stocks. A matching genus alone is insufficient.")
    parser.add_argument("--other-postures", action="store_true",help="Include optional posture comparisons")
    parser.add_argument("--body-length-mm", type=positive,help="Typical body length for length-normalized displacement")
    parser.add_argument("--cutpoints", type=Path,help="Add decisions using a recalibrated-threshold JSON")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--low-net-mm", type=positive, default=0.25,help="Low-displacement threshold in mm (default: 0.25)")
    limits.add_argument("--low-net-body-lengths", type=positive,help="Low-displacement threshold in typical body lengths")
    add_scale(parser)


def arena_command(a):
    from arena import detect, mask_for
    from media import VideoSource
    from portable_tracking import opening_samples
    movie = VideoSource(a.video, a.sequence_fps)
    if a.background:
        image = np.load(a.background, allow_pickle=False)
        if image.shape != (movie.height, movie.width):
            raise ValueError("Background shape must equal the native video height and width.")
    else:
        image = np.median(opening_samples(movie,count=5), axis=0)
    shape = image.shape
    areas = detect(np.rint(image/4).clip(0,255).astype(np.uint8), a.expected_arenas)
    if a.masks and a.masks.exists():
        raise FileExistsError("Use a fresh --masks path.")
    output(a.out, {"width":movie.width, "height":movie.height, "arenas":areas})
    if a.masks:
        with new_output(a.masks) as file:
            np.savez_compressed(file, **{area["id"]:mask_for(shape,area) for area in areas})


def main():
    from calibration import add_arguments as add_calibration, calibrate
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    import reuse_export
    import studio
    studio.add_parser(sub)
    reuse_export.add_parser(sub)
    add_track(sub.add_parser("track",help="Track one animal per arena"))
    add_calibration(sub.add_parser("calibrate",help="Estimate millimeters per pixel offline"))
    p = sub.add_parser("confirm",help="Generate a local arena and body-length confirmation page")
    p.add_argument("--video",type=Path,required=True,help="Source recording or image sequence")
    p.add_argument("--sequence-fps",help="Frame rate of an image sequence")
    p.add_argument("--background",type=Path,help="Optional aligned empty-arena background NPY")
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--geometry",type=Path,help="Optional legacy ellipse proposals")
    layout.add_argument("--manual",action="store_true",help="Start with no proposals and draw one or more arenas")
    p.add_argument("--expected-arenas",type=positive_int,help="Expected number of arena proposals")
    p.add_argument("--suggest-body-length",action="store_true",help="Estimate initial body lengths for review")
    p.add_argument("--body-frame",type=int,help="Optional later frame to display while drawing a body length")
    p.add_argument("--out",type=Path,required=True,help="New offline confirmation HTML")
    add_scale(p)
    p = sub.add_parser("arena",help="Detect arena proposals and export masks")
    p.add_argument("--video",type=Path,required=True,help="Source recording or image sequence")
    p.add_argument("--sequence-fps",help="Frame rate of an image sequence")
    p.add_argument("--background",type=Path,help="Optional aligned empty-arena background NPY")
    p.add_argument("--expected-arenas",type=positive_int,help="Expected number of arena proposals")
    p.add_argument("--out",type=Path,required=True,help="New arena proposal JSON")
    p.add_argument("--masks",type=Path,help="Optional new NPZ containing binary arena masks")
    for name in ("window","axes"):
        p = sub.add_parser(name)
        p.add_argument("--clips",required=True,type=Path,help="Directory containing the tracked recording directories")
        p.add_argument("--clip",required=True,type=clip_id,help="Tracked recording directory name")
        p.add_argument("--arena","--side",dest="side",required=True,help="Confirmed arena ID or legacy left/right selector")
        p.add_argument("--out",required=True,type=Path,help="New result file (JSON for window, NPZ for axes)")
        if name=="window":
            add_window(p)
    p = sub.add_parser("reproduce",help="Reproduce discovery-batch results")
    p.add_argument("--out",required=True,type=Path,help="New discovery replay JSON")
    p = sub.add_parser("run",help="Run recordings defined in project.yaml")
    p.add_argument("--config",required=True,type=Path,help="Batch YAML file. Relative paths resolve from its directory.")
    p.add_argument("--jobs",type=int,default=1,help="Recording workers. 0 selects the memory-limited automatic count (default: 1).")
    p = sub.add_parser("report",help="Rebuild the offline report from saved run results")
    p.add_argument("--run-dir",required=True,type=Path,help="Batch results directory containing report_input.json")
    try:
        a = parser.parse_args()
        if a.command=="track": track(a)
        elif a.command=="studio": studio.launch(a)
        elif a.command=="export":
            reuse_export.export(a)
            print(a.out)
        elif a.command=="axes": centerlines(a)
        elif a.command=="window": output(a.out,compute_window(a))
        elif a.command=="calibrate": calibrate(a)
        elif a.command=="arena": arena_command(a)
        elif a.command=="confirm":
            from confirmed_arenas import make_page
            make_page(a)
        elif a.command=="run":
            from batch_run import run
            import motion as pipeline
            run(a.config, pipeline.add_track, pipeline.add_window, pipeline.track, pipeline.compute_window,
                pipeline.centerlines, pipeline.output, jobs=a.jobs)
        elif a.command=="report":
            from report import render
            print(render(a.run_dir))
        else:
            fixture=Path(__file__).resolve().parent/"examples/discovery/all_behavior_features.csv"
            if not fixture.is_file():
                raise ValueError("Discovery replay requires the restricted reviewer bundle; this runtime-only archive omits study fixtures.")
            output(a.out,descriptive(reproduction(),keep_activity=True))
    except (ValueError,OSError,TypeError,KeyError,IndexError,StopIteration,RuntimeError,OverflowError,ZeroDivisionError,av.error.FFmpegError) as error:
        parser.exit(2,f"Error: {error}\nCheck paths and formats with the subcommand's --help.\n")


if __name__=="__main__":
    main()
