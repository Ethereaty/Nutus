"""Configuration-driven track, window, axis and offline report pipeline."""
import argparse
import bisect
import csv
import json
import os
import sys
from pathlib import Path

import yaml

from public_io import read_tracking, safe_name

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg"}
TRACK_KEYS = {"background", "arenas", "rings", "expected_arenas", "sequence_fps", "position_rescue",
              "body_length_mm", "full_min_px", "mm_per_px", "calibration", "portable", "sample_fps",
              "tracking_profile", "background_mode", "videotoolbox", "arena_workers"}
WINDOW_KEYS = {"window_seconds", "low_net_mm", "low_net_body_lengths", "culture_group", "study_culture", "clocks",
               "other_postures", "group", "cutpoints", "body_length_mm", "mm_per_px", "calibration"}
PATH_KEYS = {"background", "arenas", "calibration", "clocks", "cutpoints"}
SEED = 20261210
MIB = 1024**2
MEMORY_RESERVE = 1536*MIB


def mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping.")
    return value


def configured(parser, values, base):
    argv = []
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value,bool) and key not in {"position_rescue","portable","videotoolbox","other_postures"}:
            raise ValueError(f"{key} expects a value, not a boolean.")
        if value is False:
            continue
        argv.append("--"+key.replace("_","-"))
        if value is True:
            continue
        if key == "rings":
            if not isinstance(value,list) or len(value)!=2:
                raise ValueError("rings needs a list with left and right .npz paths.")
            argv.extend(str((base / path).resolve()) for path in value)
        elif key in PATH_KEYS:
            argv.append(str((base / value).resolve()))
        else:
            argv.append(str(value))
    try:
        return parser.parse_args(argv)
    except SystemExit as error:
        raise ValueError("Invalid project YAML option; use track/window --help to check parameters.") from error


def _available_memory_bytes():
    try:
        if sys.platform == "win32":
            import ctypes
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        elif sys.platform == "darwin":
            import re
            import subprocess
            text = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL)
            match = re.search(r"page size of (\d+) bytes", text)
            page_size = int(match.group(1)) if match else 4096
            pages = 0
            for label in ("Pages free", "Pages inactive", "Pages speculative"):
                match = re.search(rf"{re.escape(label)}:\s+(\d+)", text)
                if match:
                    pages += int(match.group(1))
            if pages:
                return pages * page_size
        elif sys.platform.startswith("linux"):
            available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
            return int(available.split()[1]) * 1024
    except Exception:
        pass
    return None


def _worker_count(requested, memory_per_worker_bytes):
    if requested in (None, 1):
        return 1
    try:
        requested = int(requested)
    except (TypeError, ValueError) as error:
        raise ValueError("jobs must be an integer.") from error
    if requested < 0:
        raise ValueError("jobs must be zero or positive.")
    if requested == 0:
        requested = os.cpu_count() or 1
    if requested <= 1:
        return 1
    per_worker = memory_per_worker_bytes
    available = _available_memory_bytes()
    if available is None:
        print("Warning: available physical memory is unknown; running recordings serially.", file=sys.stderr)
        return 1
    budget = max(0, available - MEMORY_RESERVE)
    by_memory = max(1, budget // max(1, per_worker))
    return max(1, int(min(requested, os.cpu_count() or 1, by_memory)))


def _worker_memory(records, base):
    estimates = []
    for _, _, options, _, _ in records:
        try:
            confirmation = json.loads((base/options["arenas"]).read_text(encoding="utf-8"))
            pixels = int(confirmation["width"])*int(confirmation["height"])
            if pixels<=0:
                raise ValueError("Invalid image dimensions")
        except (OSError,ValueError,TypeError,KeyError,OverflowError):
            pixels = 7680*4320
        # Automatic backgrounds hold several full-size sample frames in memory.
        per_pixel = 48 if options.get("background") else 88
        estimates.append(max(768*MIB,640*MIB+pixels*per_pixel))
    return max(estimates,default=768*MIB)


def _parallel_callables_ok(*callables):
    for callable_ in callables:
        if callable_ is None:
            continue
        module = getattr(callable_, "__module__", None)
        qualname = getattr(callable_, "__qualname__", None)
        if not module or not qualname or module == "__main__" or "<locals>" in qualname:
            return False
    return True


def _arena_worker(arena, *, source, name, window_options, base, destination, target,
                  starts, quick, add_window, compute_window, centerlines, output):
    parser = argparse.ArgumentParser(add_help=False)
    add_window(parser)
    windows = []
    errors = []
    for first in starts:
        w = configured(parser, window_options | {"video": source, "first": first}, base)
        w.clips, w.clip, w.side, w.source_verified = destination, name, arena, True
        path = target / "windows" / arena / f"frame_{first:07}.json"
        try:
            output(path, compute_window(w))
            windows.append((first,path))
        except ValueError as error:
            errors.append(f"{name} {arena} frame {first}: {error}")
            windows.append((first,None))
    axis = None
    if not quick:
        axis = target/"axes"/f"{arena}.npz"
        centerlines(argparse.Namespace(clips=destination,clip=name,side=arena,out=axis))
    return arena, windows, axis, errors


def _parallel_record_worker(index, source, name, track_options, window_options, settings, base, destination,
                            add_track, add_window, track, compute_window, centerlines, output, arena_workers=1):
    from report_inputs import collect, rejected
    track_parser = argparse.ArgumentParser(add_help=False)
    add_track(track_parser)
    target = destination / name
    a = None
    warnings = []
    axes_paths = {}
    windows = {}
    errors = []
    messages = []
    try:
        a = configured(track_parser, track_options | {"video": source, "out": target}, base)
        if track is not None:
            track(a)
        else:
            # All tracks were staged before any cross-recording baseline reads.
            from media import fingerprint
            _, staged = read_tracking(target)
            if fingerprint(source) != staged["input_sha256"]["video"]:
                raise ValueError("Source changed during baseline preparation.")
        tracked, meta = read_tracking(target)
        with (tracked / "side_0_frames.csv").open(newline="", encoding="utf-8") as handle:
            times = [float(row["time_s"]) for row in csv.DictReader(handle)]
        duration = float(window_options.get("window_seconds", 2.97))
        starts = [] if meta.get("quick_mode") else window_starts(times, settings, duration)
        from functools import partial

        process_arena = partial(_arena_worker, source=source, name=name,
                                window_options=window_options, base=base, destination=destination,
                                target=target, starts=starts, quick=bool(meta.get("quick_mode")),
                                add_window=add_window, compute_window=compute_window, centerlines=centerlines,
                                output=output)
        arena_count = min(arena_workers,len(meta["arena_ids"]))
        if arena_count > 1 and not meta.get("quick_mode"):
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing

            print(f"Running {arena_count} arena workers for windows and axes.",file=sys.stderr)
            with ProcessPoolExecutor(max_workers=arena_count, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = list(pool.map(process_arena,meta["arena_ids"]))
        else:
            results = [process_arena(arena) for arena in meta["arena_ids"]]
        for arena, arena_windows, axis, arena_errors in results:
            windows[arena] = arena_windows
            if axis:
                axes_paths[arena] = axis
            errors.extend(arena_errors)
            warnings.extend(arena_errors)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        errors.append(f"{name}: {reason}")
        try:
            entry = rejected(destination, source, name, reason, a.sequence_fps if a else None)
        except Exception:
            entry = dict(id=name, status="refused", reason=reason)
        return index, entry, errors, messages
    try:
        entry = collect(destination, source, target, a, settings, window_options,
                        windows, axes_paths, SEED, warnings, verified_source=True)
    except Exception as error:
        message = f"{name}: could not prepare report inputs: {error}"
        errors.append(message)
        messages.append(message)
        entry = dict(id=name, status="report incomplete", reason=message, warnings=[message])
    return index, entry, errors, messages


def _run_parallel(records, base, destination, workers,
                  add_track, add_window, track, compute_window, centerlines, output):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from report_inputs import rejected
    results = [None] * len(records)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = []
        for index, (source, name, track_options, window_options, settings) in enumerate(records):
            futures.append(pool.submit(
                _parallel_record_worker, index, source, name, track_options, window_options, settings,
                base, destination, add_track, add_window, track, compute_window, centerlines, output))
        for index, ((source, name, _, _, _), future) in enumerate(zip(records, futures)):
            try:
                _, entry, errors, messages = future.result()
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                errors = [f"{name}: {reason}"]
                messages = []
                try:
                    entry = rejected(destination, source, name, reason, None)
                except Exception:
                    entry = dict(id=name, status="refused", reason=reason)
            results[index] = (entry, errors, messages)
    return results


def window_starts(times, settings, duration):
    if not 0 < duration < float("inf"):
        raise ValueError("Window duration must be positive and finite.")
    if "window_starts" in settings:
        values = settings["window_starts"]
        if not isinstance(values,list) or any(type(x) is not int or x<0 for x in values):
            raise ValueError("window_starts must be a list of zero-based nonnegative frame indices.")
        if len(set(values)) != len(values):
            raise ValueError("window_starts must contain distinct indices.")
        return sorted(values)
    if len(times)<2:
        return []
    step = float(settings.get("window_step_seconds",duration))
    if not 0 < step < float("inf") or (times[-1]-times[0])/step >= 2**52:
        raise ValueError("window_step_seconds must be positive and finite.")
    limit = times[-1]+(times[-1]-times[-2])+1e-9
    # Advance by source frame when step is smaller than one frame interval.
    # Multiple slots resolving to the same frame must not create duplicate windows.
    import math
    starts = []
    slot = 0
    while slot*step <= limit-times[0]-duration:
        index = bisect.bisect_left(times, times[0]+slot*step)
        if index >= len(times) or times[index]+duration > limit:
            break
        if not starts or index != starts[-1]:
            starts.append(index)
        slot = max(slot+1, math.floor((times[index]-times[0])/step)+1)
    return starts


def layout(config, base):
    allowed = TRACK_KEYS | {"video_dir", "output_dir", "recordings", "window_starts",
                            "window_step_seconds", "stages", "track", "window"}
    if set(config) - allowed:
        raise ValueError(f"Unknown project options: {set(config)-allowed}")
    global_track = mapping(config.get("track", {}), "track")
    global_window = mapping(config.get("window", {}), "window")
    if set(global_track)-TRACK_KEYS or set(global_window)-WINDOW_KEYS:
        raise ValueError("Unknown track/window YAML options: "+", ".join(sorted(
            (set(global_track)-TRACK_KEYS)|(set(global_window)-WINDOW_KEYS))))
    shared = {key:config[key] for key in TRACK_KEYS if key in config}
    per_file = mapping(config.get("recordings", {}),"recordings")
    if not all(isinstance(key, str) for key in per_file):
        raise ValueError("Recording keys must be paths.")
    if "video_dir" in config:
        if any(Path(key).name!=key for key in per_file):
            raise ValueError("With video_dir use the immediate filenames as recording keys.")
        folder = (base/config["video_dir"]).resolve()
        if not folder.is_dir():
            raise ValueError("video_dir must name an existing folder.")
        paths = [path for path in folder.iterdir()
                 if path.is_file() and not path.name.startswith("._") and path.suffix.lower() in VIDEO_EXTENSIONS]
        paths.extend(folder/name for name in per_file if (folder/name).is_dir())
        unknown = set(per_file)-{path.name for path in paths}
        if unknown:
            raise ValueError("recordings entries must be filenames in video_dir: "+", ".join(sorted(unknown)))
    else:
        overrides_by_path = {(base/name).resolve():value for name,value in per_file.items()}
        if len(overrides_by_path) != len(per_file):
            raise ValueError("Different recording keys resolve to the same source.")
        paths = list(overrides_by_path)
    if not paths:
        raise ValueError("Set video_dir to a folder containing videos or supply a recordings mapping.")
    records = []
    names = set()
    for path in sorted(paths):
        overrides = mapping(per_file.get(path.name, {}) if "video_dir" in config
                            else overrides_by_path[path], f"recordings[{path.name}]")
        unknown = set(overrides) - {"track","window","window_starts","window_step_seconds","stages"}
        if unknown:
            raise ValueError(f"Unknown recording options: {unknown}")
        name = safe_name(path.stem if path.is_file() else path.name)
        key = name.casefold()
        if key in names:
            raise ValueError(f"Recording output name collision for {path.name}. Rename one source before running.")
        names.add(key)
        track_options = shared | global_track | mapping(overrides.get("track",{}),"recording.track")
        window_options = global_window | mapping(overrides.get("window",{}),"recording.window")
        unknown = (set(track_options)-TRACK_KEYS) | (set(window_options)-WINDOW_KEYS)
        if unknown:
            raise ValueError(f"Unknown recording track/window options: {unknown}")
        for key in ("position_rescue", "portable", "videotoolbox", "other_postures"):
            value = (track_options | window_options).get(key)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{key} requires true or false.")
        settings = config | overrides
        if "window_step_seconds" in overrides and "window_starts" not in overrides:
            settings.pop("window_starts", None)
        records.append((path, name, track_options, window_options, settings))
    return records


class ProjectLoader(yaml.SafeLoader):
    """Refuse duplicate YAML keys instead of silently changing calibration."""


def _unique_mapping(loader, node, deep=False):
    result = {}
    for key, value in node.value:
        name = loader.construct_object(key, deep=deep)
        if not isinstance(name, str) or name in result:
            raise ValueError(f"Project keys must be unique strings, check line {key.start_mark.line+1}.")
        result[name] = loader.construct_object(value, deep=deep)
    return result


ProjectLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def run(config_path, add_track, add_window, track, compute_window, centerlines, output, *, jobs=1):
    base = config_path.resolve().parent
    try:
        config = mapping(yaml.load(config_path.read_text(encoding="utf-8"), Loader=ProjectLoader), "project")
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {config_path}: {error}") from error
    if "output_dir" not in config:
        raise ValueError("Set output_dir in project.yaml to a fresh folder.")
    records = layout(config,base)
    missing=[name for _,name,opts,_,_ in records
             if not opts.get("arenas") or not (base/opts["arenas"]).is_file()]
    if missing:
        raise ValueError("Run motion.py confirm and set track.arenas for each recording. Missing confirmation: "+", ".join(missing))
    destination = (base/config["output_dir"]).resolve()
    workers = _worker_count(jobs,_worker_memory(records,base)) if jobs!=1 else 1
    destination.mkdir(parents=True,exist_ok=False)
    if len(records)>1 and any(window.get("clocks") for _,_,_,window,_ in records):
        # A treatment may sort ahead of its baseline. Finish tracking first,
        # including when window analysis will run in parallel.
        parser = argparse.ArgumentParser(add_help=False)
        add_track(parser)
        for source, name, options, _, _ in records:
            track(configured(parser, options | {"video": source, "out": destination/name}, base))
        track = None
    payload = dict(seed=SEED, recordings=[])
    errors = []
    if workers > 1 and not _parallel_callables_ok(
            add_track, add_window, track, compute_window, centerlines, output):
        print("Warning: parallel jobs requested, but one or more pipeline callables are not importable; running serially.", file=sys.stderr)
        workers = 1
    if workers > 1 and len(records) > 1:
        print(f"Running {min(workers,len(records))} recording workers.",file=sys.stderr)
        # Parallel mode uses spawn so the same path works on Windows.  The caller
        # must use a normal guarded CLI entry point; interactive/notebook callers
        # should leave jobs=1 (the serial default).
        for entry, record_errors, messages in _run_parallel(
                records, base, destination, workers,
                add_track, add_window, track, compute_window, centerlines, output):
            for message in messages:
                print("Warning: "+message,file=sys.stderr)
            errors.extend(record_errors)
            payload["recordings"].append(entry)
    else:
        for index, record in enumerate(records):
            _, entry, record_errors, messages = _parallel_record_worker(
                index, *record, base, destination, add_track, add_window, track,
                compute_window, centerlines, output, arena_workers=workers)
            for message in messages:
                print("Warning: "+message,file=sys.stderr)
            errors.extend(record_errors)
            payload["recordings"].append(entry)
    if errors:
        (destination/"run_errors.txt").write_text("\n".join(errors)+"\n",encoding="utf-8")
    try:
        output(destination/"report_input.json",payload)
        from report import render
        print(render(destination))
    except Exception as error:
        print(f"Warning: report generation failed: {error}",file=sys.stderr)
        if not errors:
            raise ValueError(f"Measurements saved but report failed: {error}") from error
        try:
            (destination/"report_warning.txt").write_text(str(error)+"\n",encoding="utf-8")
        except OSError:
            pass
    if errors:
        raise ValueError(f"{len(errors)} processing errors; inspect {destination/'run_errors.txt'}. Completed results are available.")
