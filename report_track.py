#!/usr/bin/env python3
"""Build a tracking-only QC report from a completed Nutus track run."""
import argparse
import json
import math
import re
import tempfile
from pathlib import Path

# Load Nutus's normal import paths; do not call its tracking or scoring entry points.
import motion  # noqa: F401
from batch_run import SEED
from calibration import load_scale
from media import fingerprint
from public_io import read_tracking
from report import render
from report_inputs import collect


def build(args):
    out = args.out.resolve()
    target = args.track_dir.resolve()
    video = args.video.resolve()
    if out.exists() or out.is_relative_to(target):
        raise ValueError("Choose a fresh --out directory outside the tracking results.")
    if video.is_dir() and out.is_relative_to(video):
        raise ValueError("Choose an output directory outside the input image sequence.")
    _, meta = read_tracking(target)
    recorded = meta.get("input_sha256", {}).get("video")
    if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
        raise ValueError("The track metadata has no source SHA-256; cannot verify this recording.")
    if fingerprint(video) != recorded:
        raise ValueError("The supplied recording does not match the source SHA-256 in the track metadata.")
    scale = meta.get("mm_per_px")
    if args.calibration is not None and (
        scale is None or abs(load_scale(args.calibration, None)/scale - 1) > .02+1e-12
    ):
        raise ValueError("The supplied calibration scale differs from the tracking scale by more than 2% or tracking was uncalibrated.")
    args.sequence_fps = meta.get("sequence_fps")
    args.mm_per_px = None
    args.calibration = args.calibration.resolve() if args.calibration else None
    warnings = [
        "Tracking-only review: displays the saved positions and contours. "
        "No window features, behaviour scores or midlines are calculated. "
        "The six frame draws per arena are a spot check, not an accuracy estimate."
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        stage.mkdir()
        entry = collect(stage, video, target, args, {}, {}, {n: [] for n in meta["arena_ids"]},
                        {}, SEED, warnings, tracking_only=True, verified_source=True)
        (stage / "report_input.json").write_text(
            json.dumps({"seed": SEED, "recordings": [entry]}, allow_nan=False), encoding="utf-8"
        )
        render(stage)
        stage.rename(out)
    return out / "report.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Original recording used by track")
    parser.add_argument("--track-dir", type=Path, required=True, help="Completed single-recording track output")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory for the offline QC report")
    parser.add_argument("--calibration", type=Path, help="Optional calibration JSON and sibling overlay for display")
    try:
        print(build(parser.parse_args()))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
