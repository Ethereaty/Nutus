"""Nutus Studio. Single-user loopback workbench for local videos."""

import argparse
import csv
import json
import math
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from media import VideoSource, fingerprint
from confirmed_arenas import SCHEMA

sys.path.insert(0, str(ROOT / "examples"))
from read_reuse import decode, open_data

ASSETS = ROOT / "studio_assets"
LIMIT = 60


def load(path):
    return path_json(path.read_text(encoding="utf-8"))


def path_json(text):
    return json.loads(text, parse_constant=lambda x: None)


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def stamp(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns]


def probe(filename):
    path = Path(filename).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {
        ".mov",
        ".mp4",
        ".avi",
        ".mkv",
        ".m4v",
        ".webm",
        ".mts",
        ".mxf",
    }:
        raise ValueError("Choose a local video file such as a MOV or MP4.")
    source = VideoSource(path)
    with av.open(str(path)) as stream:
        video = stream.streams.video[0]
        first = next(stream.decode(video), None)
        if first is None or first.pts is None:
            raise ValueError("The first frame has no valid timestamp.")
        seconds = (
            float(video.duration * video.time_base)
            if video.duration
            else (stream.duration or 0) / 1e6
        )
        fps = float(source.fps or 0)
        return dict(
            path=str(path),
            name=path.name,
            width=source.width,
            height=source.height,
            fps=fps,
            codec=video.codec_context.name,
            seconds=seconds,
            stamp=stamp(path),
            frames=video.frames or max(1, round(seconds * fps)),
            estimated=not video.frames,
            first_pts=first.pts,
        )


class Frames:
    """Keep a sequential decoder. Never label a guessed keyframe as an exact source frame."""

    # Only cache compressed video images. Arena overlays and edits are read fresh.
    cache_limit = 16 * 1024 * 1024

    def __init__(self, info):
        self.info = info
        self.container = None
        self.index = -1
        self.cache = OrderedDict()
        self.cache_bytes = 0

    def close(self):
        self.cache.clear()
        self.cache_bytes = 0
        self._close_decoder()

    def _close_decoder(self):
        if self.container:
            self.container.close()
        self.container = None
        self.index = -1

    def reset(self):
        self._close_decoder()
        self.container = av.open(self.info["path"])
        self.stream = self.container.streams.video[0]
        self.iterator = self.container.decode(self.stream)

    def get(self, n, pts=None):
        if stamp(self.info["path"]) != self.info["stamp"]:
            raise ValueError("The source video changed. Reopen it to continue.")
        if n < 0:
            raise ValueError("Invalid frame number.")
        if n in self.cache:
            actual, image, seconds = self.cache[n]
            if pts is not None and actual != pts:
                raise ValueError("Video and tracking timestamps differ.")
            self.cache.move_to_end(n)
            return image, seconds
        if self.container is None or n < self.index or n - self.index > 60:
            self.reset()
            if n and pts is not None:
                try:
                    self.container.seek(int(pts), stream=self.stream)
                    self.iterator = self.container.decode(self.stream)
                    for frame in self.iterator:
                        if frame.pts == pts:
                            self.frame = frame
                            self.index = n
                            break
                        if frame.pts > pts:
                            break
                except (av.error.FFmpegError, ValueError, TypeError):
                    pass
                if self.index < 0:
                    self.reset()
        while self.index < n:
            frame = next(self.iterator, None)
            if frame is None:
                raise ValueError("End of video.")
            self.index += 1
            self.frame = frame
        if pts is not None and self.frame.pts != pts:
            raise ValueError("Video and tracking timestamps differ.")
        f = self.frame
        factor = min(1, 2304 / f.width, 1800 / f.height)
        image = f.reformat(
            width=max(1, round(f.width * factor)),
            height=max(1, round(f.height * factor)),
            format="bgr24",
        ).to_ndarray()
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Could not render this frame.")
        jpeg = encoded.tobytes()
        seconds = float((f.pts - self.info["first_pts"]) * self.stream.time_base)
        if len(jpeg) <= self.cache_limit:
            self.cache[n] = f.pts, jpeg, seconds
            self.cache_bytes += len(jpeg)
            while self.cache_bytes > self.cache_limit or len(self.cache) > 64:
                _, (_, evicted, _) = self.cache.popitem(last=False)
                self.cache_bytes -= len(evicted)
        return jpeg, seconds


def validate(job):
    if (
        job["purpose"] not in ("position", "outline", "shape")
        or type(job["preview"]) is not bool
    ):
        raise ValueError("Choose the measurements to include.")
    scale = job["scale"]
    if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Enter a positive scale.")
    if not job["arenas"]:
        raise ValueError("Draw at least one arena.")
    used = set()
    for a in job["arenas"]:
        if not re.fullmatch("[A-Za-z0-9_-]+", a["id"]) or a["id"].casefold() in used:
            raise ValueError(
                "Use unique IDs with letters, digits, underscores and hyphens."
            )
        used.add(a["id"].casefold())
        if not a.get("body_length_mm") or not a["body_length_mm"] > 0:
            raise ValueError("Enter a typical body length for each arena.")


def depth(contours):
    """Frame-level max defect / hull diameter (NutusOutline, not inertia major)."""
    from scipy.spatial.distance import pdist

    if not contours:
        return None
    try:
        c = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        if cv2.contourArea(hull) <= 0:
            return None
        diameter = float(pdist(hull.reshape(-1, 2)).max())
        ids = np.sort(cv2.convexHull(c, returnPoints=False), axis=0)[::-1].copy()
        defects = cv2.convexityDefects(c, ids) if len(c) > 3 else None
        return (
            0.0
            if defects is None
            else float(defects.reshape(-1, 4)[:, 3].max()) / (256 * diameter)
        )
    except cv2.error:
        return None


def axis_status(value):
    return {
        "多连通域": "multiple_components",
        "轮廓有孔": "holes",
        "无可用主骨架": "no_skeleton",
        "中线越出掩膜": "outside",
    }.get(value, value)


def summarize(folder, job):
    meta = load(folder / "track/tracker/metadata.json")
    scale = meta["mm_per_px"]
    summary = dict(
        preview=job["preview"],
        purpose=job["purpose"],
        scale=scale,
        arenas=[],
        warnings=meta.get("warnings", []),
        profile=meta.get("segmentation_profile", "reference"),
    )
    with (
        closing(sqlite3.connect(folder / "data.sqlite")) as db,
        (folder / "metrics.csv").open("x", newline="", encoding="utf-8-sig") as out,
    ):
        db.row_factory = sqlite3.Row
        db.execute(
            "CREATE TABLE studio_metrics (arena TEXT, frame INTEGER, seconds REAL, area REAL, depth REAL, ratio REAL, x REAL, y REAL, PRIMARY KEY(arena,frame))"
        )
        kind = "preview" if job["preview"] else "full"
        info = json.loads(db.execute("SELECT json FROM metadata").fetchone()[0])
        info["studio"] = {
            "scope": kind,
            "practice": bool(job.get("demo")),
            "purpose": job["purpose"],
            "depth_denominator": "hull_diameter",
        }
        db.execute("UPDATE metadata SET json=?", (json.dumps(info, allow_nan=False),))
        writer = csv.writer(out)
        writer.writerow(
            "arena source_frame time_s x_mm y_mm position_source position_status area_mm2 mask_status depth_hull_diameter depth_status axis_arc_mm chord_arc_ratio centerline_status run_scope practice mm_per_px".split()
        )
        for name in meta["arena_ids"]:
            valid = masks = axes = frames = 0
            for row in db.execute(
                "SELECT * FROM observations WHERE arena=? ORDER BY source_frame",
                (name,),
            ):
                frames += 1
                x, y = [
                    None if row[k] is None else row[k] * scale for k in ("x_px", "y_px")
                ]
                valid += x is not None
                masks += row["mask_status"] == "ok"
                axes += row["centerline_status"] == "ok"
                area = d = arc = ratio = None
                ds = "not_requested"
                if job["purpose"] != "position":
                    _, contours, line = decode(row)
                    area = None if row["area_px"] is None else row["area_px"] * scale**2
                    d = depth(contours)
                    ds = (
                        row["contour_status"]
                        if row["contour_status"] != "ok"
                        else ("ok" if d is not None else "degenerate")
                    )
                    if line is not None:
                        line = line.astype(float)
                        length = float(
                            np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
                        )
                        if length > 0:
                            arc = length * scale
                            ratio = float(np.linalg.norm(line[-1] - line[0]) / length)
                key = (name, row["source_frame"], row["time_s"])
                writer.writerow(
                    (
                        *key,
                        x,
                        y,
                        row["position_source"],
                        row["position_status"],
                        area,
                        row["mask_status"],
                        d,
                        ds,
                        arc,
                        ratio,
                        axis_status(row["centerline_status"]),
                        kind,
                        int(bool(job.get("demo"))),
                        scale,
                    )
                )
                db.execute(
                    "INSERT INTO studio_metrics VALUES(?,?,?,?,?,?,?,?)",
                    (*key, area, d, ratio, x, y),
                )
            summary["arenas"].append(
                dict(id=name, positions=valid, masks=masks, axes=axes)
            )
            summary["frames"] = frames
        db.commit()
    save(folder / "summary.json", summary)


def series(folder, name):
    with open_data(folder / "data.sqlite") as db:
        return [
            list(row)
            for row in db.execute(
                "SELECT seconds,area,depth,ratio,x,y FROM studio_metrics WHERE arena=? ORDER BY frame",
                (name,),
            )
        ]


def overlay(folder, name, index):
    with open_data(folder / "data.sqlite") as db:
        row = db.execute(
            "SELECT * FROM observations WHERE arena=? AND source_frame=?", (name, index)
        ).fetchone()
        if row is None:
            raise ValueError("No tracking record for this frame.")
        _, cs, line = decode(row)
        return dict(
            pts=row["pts"],
            x=row["x_px"],
            y=row["y_px"],
            source=row["position_source"],
            mask=row["mask_status"],
            axis=axis_status(row["centerline_status"]),
            contours=[
                cv2.approxPolyDP(c, 0.45, True).reshape(-1, 2).tolist()
                for c in cs or []
            ],
            line=line.tolist() if line is not None else None,
        )


def execute(folder, job):
    import motion
    import reuse_export

    validate(job)
    path = Path(job["video"])
    if job.get("stamp", stamp(path)) != stamp(path):
        raise ValueError("The source video changed.")

    def progress(stage, n=0):
        save(folder / "progress.json", dict(stage=stage, n=n))

    progress("Checking video and arenas")

    class StudioSource(VideoSource):
        def iter_frames(self):
            for frame in islice(
                super().iter_frames(), LIMIT if job["preview"] else None
            ):
                if frame[0] % 15 == 0:
                    progress("Tracking", frame[0] + 1)
                yield frame

    source = StudioSource(path)
    layout = folder / "arenas.json"
    save(
        layout,
        dict(
            schema=SCHEMA,
            confirmed=True,
            width=source.width,
            height=source.height,
            source_sha256=fingerprint(path),
            scale_mm_per_px=job["scale"],
            arenas=job["arenas"],
        ),
    )
    parser = argparse.ArgumentParser()
    motion.add_track(parser)
    opts = parser.parse_args(
        ["--video", str(path), "--arenas", str(layout), "--out", str(folder / "track")]
    )
    opts.portable = job["preview"]
    if job.get("background"):
        opts.background = Path(job["background"])
    motion.track(opts, source=source)
    if job["preview"]:
        file = folder / "track/tracker/metadata.json"
        save(file, load(file) | dict(studio_preview=True, preview_frame_limit=LIMIT))
    progress("Building the SQLite export")
    reuse_export.export(
        argparse.Namespace(
            clip_dir=opts.out,
            out=folder / "data.sqlite",
            animals=None,
            arena=None,
            every=1,
            centerline="direct" if job["purpose"] == "shape" else "none",
        )
    )
    progress("Summarizing frame measurements")
    summarize(folder, job)


def choose(kind):
    if sys.platform == "darwin":
        cmd = [
            "osascript",
            "-e",
            'POSIX path of (choose file with prompt "Nutus Studio")',
        ]
    else:
        cmd = [
            sys.executable,
            "-c",
            'from tkinter import Tk,filedialog; root=Tk(); root.withdraw(); print(filedialog.askopenfilename(title="Nutus Studio"))',
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode and "-128" not in res.stderr:
        raise ValueError("File picker unavailable. Paste a full path instead.")
    return res.stdout.strip() if res.returncode == 0 else ""


class Workspace:
    def __init__(self, root, demo=None):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.demo = demo
        self.lock = threading.RLock()
        self.video = self.decoder = self.child = self.active = self.current = None
        self.config = {}
        self.nonce = secrets.token_urlsafe(28)
        if demo:
            try:
                self.open_demo()
            except Exception as e:
                print("Example unavailable", e, file=sys.stderr)

    def select(self, path, config=None, folder=None):
        info = probe(path)
        if config and config.get("stamp", info["stamp"]) != info["stamp"]:
            raise ValueError(
                "The original video has changed. Saved overlays cannot be aligned."
            )
        if self.decoder:
            self.decoder.close()
        self.video = info | dict(key=secrets.token_hex(12))
        self.decoder = Frames(self.video)
        self.config = config or {}
        self.current = folder
        return self.state()

    def open_demo(self):
        if not self.demo:
            raise ValueError("No local example configured.")
        job = load(self.demo / "job.json")
        return self.select(
            job["video"],
            job,
            self.demo if (self.demo / "summary.json").is_file() else None,
        )

    def state(self):
        return dict(
            video=self.video,
            config=self.config,
            demo=bool(self.demo),
            busy=self.busy(),
            root=str(self.root),
            summary=load(self.current / "summary.json") if self.current else None,
        )

    def busy(self):
        return self.child is not None and self.child.poll() is None

    def start(self, body):
        job = {
            k: body.get(k)
            for k in ("arenas", "scale", "purpose", "preview", "background")
        }
        job.update(video=self.video["path"], stamp=self.video["stamp"])
        if self.config.get("demo") and self.config.get("video") == job["video"]:
            job["demo"] = True
            job["estimatedBackground"] = self.config.get("estimatedBackground")
            job["focus"] = self.config.get("focus")
        validate(job)
        if job["background"]:
            bg = Path(job["background"]).expanduser().resolve()
            if bg.suffix.lower() != ".npy" or not bg.is_file():
                raise ValueError(
                    "Choose an aligned .npy background or remove the current one."
                )
            job["background"] = str(bg)
        folder = self.root / (
            time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        )
        folder.mkdir()
        save(folder / "job.json", job)
        with (folder / "run.log").open("w", encoding="utf-8") as log:
            self.child = subprocess.Popen(
                [sys.executable, "-B", str(ROOT / "studio.py"), str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.active = folder
        self.config = job
        self.current = None
        return dict(id=folder.name)

    def api(self, action, b):
        if action == "state":
            return self.state()
        if action == "history":
            results = []
            for f in sorted(self.root.glob("*/summary.json"), reverse=True):
                if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", f.parent.name):
                    continue
                config = load(f.parent / "job.json")
                results.append(
                    dict(
                        id=f.parent.name,
                        name=Path(config["video"]).name,
                        preview=config["preview"],
                        frames=load(f)["frames"],
                        count=len(config["arenas"]),
                    )
                )
            return results
        if action == "status":
            if self.active is None:
                return self.state()
            if self.busy():
                progress = self.active / "progress.json"
                return dict(
                    busy=True,
                    **(
                        load(progress)
                        if progress.exists()
                        else dict(stage="Preparing analysis", n=0)
                    ),
                )
            if self.child.returncode or not (self.active / "summary.json").is_file():
                err = self.active / "error.json"
                raise ValueError(
                    load(err)["error"]
                    if err.exists()
                    else "Analysis stopped. Check the run log."
                )
            self.current = self.active
            return self.state()
        if action == "cancel":
            if self.busy():
                self.child.terminate()
                self.child.wait()
            self.active = None
            return self.state()
        if action == "choose":
            return dict(path=choose(b.get("kind")))
        if action in ("open", "demo", "history-open", "start") and self.busy():
            raise ValueError("Finish or stop the current run first.")
        if action == "open":
            state = self.select(b["path"])
            self.active = None
            return state
        if action == "demo":
            state = self.open_demo()
            self.active = None
            return state
        if action == "history-open":
            if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", b["id"]):
                raise ValueError("Invalid run ID.")
            folder = self.root / b["id"]
            job = load(folder / "job.json")
            if not (folder / "summary.json").is_file():
                raise ValueError("This run is incomplete.")
            state = self.select(job["video"], job, folder)
            self.active = None
            return state
        if action == "folder":
            folder = (
                self.current
                if self.current and self.current != self.demo
                else self.root
            )
            if sys.platform == "win32":
                os.startfile(str(folder))
            else:
                subprocess.Popen(
                    ["open" if sys.platform == "darwin" else "xdg-open", str(folder)]
                )
            return {}
        if self.video is None or b.get("key") != self.video["key"]:
            raise ValueError("Another video is open. Reload Studio.")
        if action == "start":
            return self.start(b)
        if action == "frame":
            n = int(b["frame"])
            pts = None
            if self.current and n < load(self.current / "summary.json")["frames"]:
                with open_data(self.current / "data.sqlite") as db:
                    pts = db.execute(
                        "SELECT pts FROM observations WHERE arena=? AND source_frame=?",
                        (self.config["arenas"][0]["id"], n),
                    ).fetchone()[0]
            return self.decoder.get(n, pts)
        if self.current:
            if action == "series":
                return series(self.current, b["arena"])
            if action == "overlay":
                i = int(b["frame"])
                data = overlay(self.current, b["arena"], i)
                if b.get("ghosts"):
                    count = load(self.current / "summary.json")["frames"]
                    data["ghosts"] = [
                        overlay(self.current, b["arena"], j)["contours"]
                        if 0 <= j < count
                        else []
                        for j in (i - 1, i + 1)
                    ]
                return data
            if action == "tips":
                import landmarks

                folder = (
                    self.root / "example-edits"
                    if self.current == self.demo
                    else self.current / "edits"
                )
                if b.get("saved_only") and not folder.is_dir():
                    return {}
                with open_data(self.current / "data.sqlite") as db:
                    return landmarks.review(db, folder, b["arena"], b)
            if action == "download" and b["file"] in (
                "metrics.csv",
                "data.sqlite",
                "arenas.json",
                "track/measurements.csv",
            ):
                return self.current / b["file"]
        raise ValueError("This action is unavailable.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def reply(self, data, mime="application/json", code=200, clock=None):
        if mime == "application/json":
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        if clock is not None:
            self.send_header("X-Time", str(clock))
        self.send_header(
            "Content-Length",
            str(data.stat().st_size if isinstance(data, Path) else len(data)),
        )
        self.end_headers()
        if isinstance(data, Path):
            with data.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)
        else:
            self.wfile.write(data)

    def do_GET(self):
        files = {
            "/": (ASSETS / "index.html", "text/html; charset=utf-8"),
            "/studio.css": (ASSETS / "studio.css", "text/css"),
            "/tips.js": (ASSETS / "tips.js", "text/javascript"),
            "/studio.js": (ASSETS / "studio.js", "text/javascript"),
            "/logo.svg": (ROOT / "docs/assets/logo-light.svg", "image/svg+xml"),
        }
        if not self.allowed() or self.path not in files:
            self.send_error(404)
            return
        self.reply(*files[self.path])

    def do_POST(self):
        w = self.server.workspace
        if not self.allowed() or self.headers.get("X-Nutus") != w.nonce:
            self.send_error(403)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 2000000:
                raise ValueError("Invalid request size.")
            body = path_json(self.rfile.read(n))
            with w.lock:
                data = w.api(self.path.removeprefix("/api/"), body)
            if isinstance(data, tuple):
                self.reply(data[0], "image/jpeg", clock=data[1])
            elif isinstance(data, Path):
                self.reply(data, "application/octet-stream")
            else:
                self.reply(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.reply(dict(error=str(e) or "Could not read this file."), code=400)


def add_parser(sub):
    parser = sub.add_parser("studio", help="Open the local Nutus video workbench")
    parser.add_argument("--out", type=Path, default=Path("nutus-results"))
    parser.add_argument(
        "--demo", type=Path, help="Optional trusted local demonstration folder"
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")


def launch(a):
    w = Workspace(a.out, a.demo.resolve() if a.demo else None)
    if a.video:
        w.select(a.video)
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as server:
        server.workspace = w
        url = f"http://127.0.0.1:{server.server_port}/#{w.nonce}"
        print("Nutus Studio", url, flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if w.decoder:
                w.decoder.close()
            if w.busy():
                w.child.terminate()
                w.child.wait()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        execute(folder, load(folder / "job.json"))
    except Exception as exc:
        save(folder / "error.json", dict(error=str(exc) or type(exc).__name__))
        raise
