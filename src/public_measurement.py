"""Portable output, timestamp windows and model scope."""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from media import selected_frames, to_bgr
from public_io import write_rows

NAMES = {
    "c17_features": "local_activity_features",
    "local_activity": "local_activity_model",
    "curl_ABC_ABCD": "curl_comparison_models",
    "features_T1": "frame_difference_features",
    "curl_C24": "curl_rule",
    "curl_C24_inputs": "curl_rule_inputs",
    "ABC": "motion_and_contour",
    "ABCD": "motion_contour_and_shape",
    "Δ": "paired_difference",
    "Δ全列": "paired_difference_all_columns",
    "侧立": "side standing",
    "贴壁": "wall",
    "离壁": "off_wall",
    "缺测": "unavailable",
    "不可判": "undetermined",
    "是": "yes",
    "否": "no",
    "固定规则": "fixed_rule",
    "固定模型": "fixed_model",
    "特征缺测": "missing_features",
    "缺同虫可用基线时钟": "missing_usable_baseline_clock",
    "未建立": "model_not_established",
    "合格相邻步或原灰度记录不足": "insufficient_valid_frame_pairs",
    "同帧记录未对齐": "mismatched_frame_records",
}
# Study culture identifiers denote provenance, never taxonomic identification.
STUDY_CULTURES = ("mesostoma", "girardia", "dugesia")
LEGACY_LABELS = {
    "mesostoma ehrenbergii": "mesostoma",
    "girardia cf. tigrina": "girardia",
    "guizhou dugesia": "dugesia",
    "dugesia sp. (guizhou)": "dugesia",
}
TRAINING_DOMAIN = {
    "study_culture_ids": list(STUDY_CULTURES),
    "native_resolution_px": {"width": 7680, "height": 4320},
    "frame_rate_hz": 30000/1001,
    "layout": "two overhead pools with one animal each",
    "imaging": "original study magnification, lighting and aligned wet background",
}


def descriptive(value, *, keep_activity=False):
    if isinstance(value, dict):
        return {(k if keep_activity and k == "local_activity" else NAMES.get(k, k)):
                descriptive(v, keep_activity=keep_activity) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [descriptive(v, keep_activity=keep_activity) for v in value]
    if isinstance(value, str):
        return NAMES.get(value, value)
    return value


def domain(metadata, arena, culture, study_culture=None, *, warn=True):
    label = " ".join((culture or "").casefold().split())
    genus = LEGACY_LABELS.get(label, label.split(" ")[0])
    if study_culture is not None and (
        study_culture not in STUDY_CULTURES or (label and genus != study_culture)
    ):
        raise ValueError("Study culture is unknown or conflicts with the declared culture group.")
    measured = (metadata["native_width"], metadata["native_height"])
    outside = (measured != (7680, 4320) or not metadata.get("reference_clock")
               or len(metadata["arena_ids"]) != 2 or not study_culture
               or metadata.get("background_method") != "supplied"
               or bool(metadata.get("quick_mode")))
    if outside and warn:
        print("Warning: recording or culture provenance outside or unverified for the behavior models.", file=sys.stderr)
    return {"training_domain": TRAINING_DOMAIN, "out_of_training_domain": outside,
            "training_domain_check": "nominal_metadata_only_not_acquisition_or_transfer_validation",
            "declared_culture_group": culture, "study_culture_id": study_culture,
            "sideStand_eligible": (study_culture or genus) in ("dugesia", "girardia"),
            "arena": arena}


def validate_positions(frames, records, arena):
    if len(frames) != len(records):
        raise ValueError("Position and tracking record counts differ.")
    for row, rec in zip(frames, records):
        if (row["frame"] != rec["frame"] or rec["arena"] != arena
                or row["time_s"] != rec.get("time_s")
                or rec.get("break_before") not in {"0", "1"}):
            raise ValueError("Position and tracking frame, time, arena or break mismatch.")
        x, y = rec["x_px"], rec["y_px"]
        valid = row["quality_flag"] == "ok" and row["x"] and row["y"]
        expected = "tracker" if valid else "image" if x else "unknown"
        if (rec["source"] != expected or bool(x) != bool(y)
                or (x and not all(math.isfinite(float(v)) for v in (x,y)))
                or (valid and (not x or float(x)!=float(row["x"]) or float(y)!=float(row["y"])))):
            raise ValueError("Inconsistent rescued position or source.")


def portable_export(target, tracked, clip, metadata, mm_per_px):
    fields = "id time_s arena x_mm y_mm area_mm2 length_mm mode quality".split()
    quick = metadata.get("quick_mode")
    if quick:
        fields += ["analysis_mode", "source_frame"]
    else:
        fields += ["source_frame"]
    fields += ["position_source", "morphology_status"]
    def convert(value, exponent=1):
        return (f"{float(value)*mm_per_px**exponent:.9g}"
                if value not in ("",None) and mm_per_px is not None else "")
    def rows():
        for index, arena in enumerate(metadata["arena_ids"]):
            rows_path = tracked/f"side_{index}_frames.csv"
            rescue_path = tracked/f"side_{index}_positions.csv"
            rescue = None
            if rescue_path.exists():
                with rescue_path.open(encoding="utf-8", newline="") as handle:
                    rescue = list(csv.DictReader(handle))
            with rows_path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if rescue is not None:
                    reader = list(reader)
                    validate_positions(reader, rescue, arena)
                for j, row in enumerate(reader):
                    valid = row["quality_flag"] == "ok"
                    x, y = (row["x"], row["y"]) if valid else ("", "")
                    quality = row["quality_flag"]
                    position_source = "tracker" if x and y else "unknown"
                    if rescue is not None:
                        rec = rescue[j]
                        x, y = rec["x_px"], rec["y_px"]
                        position_source = rec["source"]
                        quality = ("rescued" if rec["source"] == "image" else
                                   quality if rec["source"] == "tracker" else "unknown")
                    morphology = valid and row.get("mode","full") == "full" and not quick
                    result = dict(id=f"{clip}/{arena}", time_s=row["time_s"], arena=arena,
                               x_mm=convert(x), y_mm=convert(y),
                               area_mm2=convert(row["area"],2) if morphology else "",
                               length_mm=convert(row["major"]) if morphology else "",
                               mode=row.get("mode", "full"), quality=quality)
                    mode = row.get("mode","full")
                    fallback = ("available" if mode=="full" and valid
                                else "unavailable: low_resolution" if mode=="centroid"
                                else "unavailable: detection_failed" if mode=="refused"
                                else "unavailable: tracking_quality")
                    recorded=row.get("morphology_status")
                    if recorded=="available_on_valid_frames":
                        recorded="available" if valid and mode=="full" else fallback
                    result.update(source_frame=row["frame"], position_source=position_source,
                                  morphology_status=recorded or fallback)
                    if quick:
                        result.update(analysis_mode="quick")
                    yield result
    write_rows(target/"measurements.csv", fields, rows())


def position_window(video, row, frames, metadata, body_length_px, positions_file):
    lo, hi = row["first_frame"], row["last_frame"]
    ids = row["_sample_indices"]
    scale = row["mm_per_px"]
    if metadata.get("position_rescue", {}).get("enabled") and not positions_file.is_file():
        raise ValueError("Expected saved position records are missing.")
    if positions_file.exists():
        with positions_file.open(encoding="utf-8", newline="") as f:
            positions = list(csv.DictReader(f))
        validate_positions(frames, positions, row["side"])
        xkey, ykey = "x_px", "y_px"
        valid = lambda r: bool(r[xkey] and r[ykey])
        broken = lambda r: r["break_before"] == "1"
    else:
        positions = frames
        xkey, ykey = "x", "y"
        valid = lambda r: r["quality_flag"] == "ok" and bool(r[xkey] and r[ykey])
        broken = lambda r: False
    xy = {i: np.array([float(r[xkey]),float(r[ykey])])
          for i in range(lo,hi+1) if valid(r:=positions[i])}
    pairs = [(a,b) for a,b in zip(ids,ids[1:])
             if all(j in xy for j in range(a,b+1)) and not any(broken(positions[j]) for j in range(a+1,b+1))]
    steps = [float(np.linalg.norm(xy[b]-xy[a]))*scale for a,b in pairs]
    speeds = [step/(float(frames[b]["time_s"])-float(frames[a]["time_s"]))
              for step,(a,b) in zip(steps,pairs)]
    net = float(np.linalg.norm(xy[hi]-xy[lo]))*scale if lo in xy and hi in xy else None
    relative = net/(body_length_px*scale) if net is not None and body_length_px else None
    differences = []
    samples = {j for pair in pairs for j in pair}
    gray = {}
    radius = max(4, round(.65*body_length_px)) if body_length_px else 24
    for j, image in selected_frames(video,samples,legacy=metadata.get("reference_clock",False),
                                    sequence_fps=row.get("_sequence_fps")):
        cx,cy = np.rint(xy[j]).astype(int)
        bgr = to_bgr(image)
        local = cv2.cvtColor(bgr[max(0,cy-radius):cy+radius+1,
                                 max(0,cx-radius):cx+radius+1], cv2.COLOR_BGR2GRAY)
        gray[j] = local.astype(np.int16)
    for a,b in pairs:
        if a in gray and b in gray and gray[a].shape == gray[b].shape:
            differences.append(float(np.mean(np.abs(gray[b]-gray[a]))))
    return {"centroid_net_mm": net, "net_body_lengths": relative, "sampled_steps": len(pairs),
            "sampled_path_mm": sum(steps) if len(steps)==len(ids)-1 else None,
            "median_sampled_speed_mm_s": float(np.median(speeds)) if speeds else None,
            "centroid_aligned_mean_absolute_luma_difference": float(np.median(differences)) if differences else None}
