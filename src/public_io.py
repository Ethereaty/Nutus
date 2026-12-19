"""Portable identifiers and compatibility with published tracking artifacts."""
import csv
import json
import re
import unicodedata
from pathlib import Path

_PHASE = {"清水基线": "baseline", "处理": "treatment", "药物处理": "treatment",
          "处理期": "treatment", "回清水": "recovery", "恢复": "recovery",
          "回水": "recovery", "清水恢复": "recovery"}
_RELEASE = {"可见释放区间": "visible_release", "无法核定": "unknown"}


def safe_name(stem):
    name = unicodedata.normalize("NFC", stem)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name:
        name = "recording"
    if re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", name):
        name = "_" + name
    return name


def clip_id(value):
    if safe_name(value) != value:
        raise ValueError("Use the sanitized recording directory name printed by track.")
    return value


def clocks_from(path, arena_names):
    if path is None:
        return {}
    output = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed = {"phase", "group", "clip", "status", "high_or_later_frame"}
        if not needed.issubset(reader.fieldnames or ()) or not {"side", "arena"}.intersection(reader.fieldnames or ()):
            raise ValueError("Clock CSV needs phase, group, arena (or side), clip, status and high_or_later_frame columns.")
        for record in reader:
            phase = _PHASE.get(record["phase"], record["phase"])
            status = _RELEASE.get(record["status"], record["status"])
            if phase not in {"baseline", "treatment", "recovery"} or status not in {"visible_release", "unknown"}:
                raise ValueError("Clock phase must be baseline, treatment or recovery; status must be visible_release or unknown.")
            index = arena_index(record.get("arena") or record.get("side"), arena_names)
            clip_id(record["clip"])
            if phase == "baseline":
                key = (record["group"], arena_names[index])
                if key in output:
                    raise ValueError("Clock CSV must contain at most one baseline per group and arena.")
                high = record["high_or_later_frame"]
                if status == "visible_release" and (not high or not high.isascii() or not high.isdecimal()):
                    raise ValueError("A visible_release baseline needs a nonnegative integer high_or_later_frame.")
                if status == "unknown" and high != "0":
                    raise ValueError("An unknown release needs high_or_later_frame=0.")
                if not record["group"].strip():
                    raise ValueError("A baseline needs a nonempty group.")
                output[key] = dict(record, phase=phase, status=status, side=arena_names[index])
    return output


def arena_index(value, names):
    if value in names:
        return names.index(value)
    legacy = {"L": 0, "R": 1}
    if value in legacy and legacy[value] < len(names):
        return legacy[value]
    raise ValueError("Select an arena from tracking metadata with --arena; available: " + ", ".join(names))


def read_tracking(folder):
    for directory in ("tracker", "c14"):
        file = folder / directory / "metadata.json"
        if file.is_file():
            return file.parent, json.loads(file.read_text(encoding="utf-8"))
    raise ValueError(f"Tracking metadata missing under {folder}. Run motion.py track first.")


def geometry_file(folder, clip):
    current = folder / "geometry" / "arenas.json"
    return current if current.exists() else folder / "geometry" / f"geometry_{clip[4:]}.json"


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
