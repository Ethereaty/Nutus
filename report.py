#!/usr/bin/env python3
"""report.py — offline, stdlib-only HTML report generator.

Usage:
    python report.py --run-dir /path/to/run

Or from Python:
    from pathlib import Path
    from report import render
    out = render(Path("/path/to/run"))
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

INPUT_NAME = "report_input.json"
OUTPUT_NAME = "report.html"
PNG_SIG = b"\x89PNG\r\n\x1a\n"

METRICS = (
    ("speed_mm_s", "Speed", "mm/s"),
    ("frame_difference", "Frame difference", "delta"),
    ("width_length_ratio", "Width / length ratio", "ratio"),
    ("chord_arc_ratio", "Chord / arc ratio", "ratio"),
)


# ---------------------------------------------------------------------------
# helpers


def esc(value: Any) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if isinstance(value, float):
            if value != value:
                return "NaN"
            if value == float("inf"):
                return "∞"
            if value == float("-inf"):
                return "-∞"
        try:
            if float(value).is_integer():
                return str(int(value))
        except (OverflowError, ValueError):
            pass
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(fmt(v) for v in value)
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def status_class(status: Any) -> str:
    s = str(status or "").lower()
    if s in {"ok", "good", "pass", "passed", "success", "done", "fine"}:
        return "good"
    if s in {"fail", "failed", "error", "bad", "broken"}:
        return "bad"
    return "warn"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# images


def load_image(run_dir: Path, rel: Any, json_mtime: float) -> dict:
    """Load a PNG from *inside* run_dir, resolving symlinks.

    Returns a dict with keys: ok, data_uri, rel, reason, state.
    state is one of: ok, stale, missing, unsafe, invalid.
    """
    result = {
        "ok": False,
        "data_uri": None,
        "rel": rel if isinstance(rel, str) else "",
        "reason": "",
        "state": "missing",
    }
    if not isinstance(rel, str) or not rel.strip():
        result["reason"] = "no image path provided"
        return result

    try:
        root = run_dir.resolve()
        candidate = (root / rel).resolve()
    except OSError as exc:
        result["reason"] = f"cannot resolve path: {exc}"
        return result

    try:
        candidate.relative_to(root)
    except ValueError:
        result["reason"] = "path escapes run directory after resolving symlinks"
        result["state"] = "unsafe"
        return result

    if candidate.suffix.lower() != ".png":
        result["reason"] = "not a PNG file"
        result["state"] = "invalid"
        return result

    if not candidate.is_file():
        result["reason"] = "file not found"
        return result

    try:
        raw = candidate.read_bytes()
    except OSError as exc:
        result["reason"] = f"cannot read file: {exc}"
        return result

    if not raw.startswith(PNG_SIG) or len(raw) < 33:
        result["reason"] = "invalid PNG signature"
        result["state"] = "invalid"
        return result
    if raw[12:16] != b"IHDR":
        result["reason"] = "PNG missing IHDR chunk"
        result["state"] = "invalid"
        return result

    result["ok"] = True
    result["state"] = "ok"
    result["data_uri"] = (
        "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    )

    # Run assets are written before their input manifest; age is not a stale signal.
    return result


def image_html(img: dict, alt: str, css_class: str = "shot") -> str:
    safe_alt = esc(alt)
    if img["ok"]:
        stale = ""
        if img["state"] == "stale":
            stale = (
                ' <span class="badge stale" role="status" '
                'aria-label="Stale image">STALE</span>'
            )
        return (
            f'<figure class="{esc(css_class)}">'
            f'<img src="{img["data_uri"]}" alt="{safe_alt}" loading="lazy" />'
            f"<figcaption>{safe_alt}{stale}</figcaption>"
            f"</figure>"
        )

    message = f"{alt}: image missing or invalid ({img['reason']})"
    return (
        f'<div class="missing-img" role="img" aria-label="{esc(message)}">'
        f"<span>{esc(message)}</span>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# charts


def svg_chart(
    series: Any,
    stages: list,
    title: str,
    unit: str,
    reason: Any,
    width: int = 680,
    height: int = 250,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 60, 16, 28, 42

    # Parse points, preserving nulls so that lines break correctly.
    pts: list[tuple[float, float | None]] = []
    if isinstance(series, list):
        for item in series:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            try:
                t = float(item[0])
            except (TypeError, ValueError):
                continue
            value = item[1]
            if value is None:
                pts.append((t, None))
            else:
                try:
                    pts.append((t, float(value)))
                except (TypeError, ValueError):
                    pts.append((t, None))

    stage_list: list[tuple[float, float, str]] = []
    if isinstance(stages, list):
        for st in stages:
            if not isinstance(st, dict):
                continue
            try:
                a = float(st.get("start_s"))
                b = float(st.get("end_s"))
            except (TypeError, ValueError):
                continue
            stage_list.append((a, b, fmt(st.get("phase"))))

    times = [t for t, _ in pts] + [
        x for a, b, _ in stage_list for x in (a, b)
    ]
    if not times:
        times = [0.0, 1.0]
    xmin, xmax = min(times), max(times)
    if xmax <= xmin:
        xmax = xmin + 1.0

    values = [v for _, v in pts if v is not None]
    if values:
        ymin, ymax = min(values), max(values)
    else:
        ymin, ymax = 0.0, 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    y_pad = (ymax - ymin) * 0.08
    ymin -= y_pad
    ymax += y_pad

    def sx(t: float) -> float:
        return pad_l + (t - xmin) / (xmax - xmin) * (width - pad_l - pad_r)

    def sy(v: float) -> float:
        return pad_t + (ymax - v) / (ymax - ymin) * (height - pad_t - pad_b)

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{esc(title)} chart" xmlns="http://www.w3.org/2000/svg" '
        'class="chart">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" />',
    ]

    # Stage backgrounds.
    for a, b, phase in stage_list:
        a2 = max(xmin, min(xmax, a))
        b2 = max(xmin, min(xmax, b))
        if b2 < a2:
            a2, b2 = b2, a2
        if b2 - a2 <= 0.0:
            continue
        x1, x2 = sx(a2), sx(b2)
        parts.append(
            f'<rect x="{x1:.1f}" y="{pad_t}" width="{x2 - x1:.1f}" '
            f'height="{height - pad_t - pad_b}" fill="#eef3fa" '
            'stroke="#c5d1e3" stroke-dasharray="2 3" />'
        )
        if phase:
            parts.append(
                f'<text x="{(x1 + x2) / 2:.1f}" y="{pad_t - 8}" '
                f'text-anchor="middle" font-size="10" fill="#33475f">'
                f"{esc(phase)}</text>"
            )

    # Axes and ticks.
    for i in range(6):
        x = sx(xmin + (xmax - xmin) * i / 5.0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{height - pad_b}" x2="{x:.1f}" '
            f'y2="{height - pad_b + 4}" stroke="#555" />'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - pad_b + 18}" '
            f'text-anchor="middle" font-size="11">'
            f"{esc(fmt(xmin + (xmax - xmin) * i / 5.0))}</text>"
        )

    for i in range(5):
        y = sy(ymin + (ymax - ymin) * i / 4.0)
        parts.append(
            f'<line x1="{pad_l - 4}" y1="{y:.1f}" x2="{pad_l}" '
            f'y2="{y:.1f}" stroke="#555" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11">'
            f"{esc(fmt(ymin + (ymax - ymin) * i / 4.0))}</text>"
        )

    parts.append(
        f'<line x1="{pad_l}" y1="{height - pad_b}" '
        f'x2="{width - pad_r}" y2="{height - pad_b}" stroke="#555" />'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" '
        f'y2="{height - pad_b}" stroke="#555" />'
    )
    parts.append(
        f'<text x="{(pad_l + width - pad_r) / 2:.1f}" y="{height - 6}" '
        'text-anchor="middle" font-size="12">time (s)</text>'
    )
    parts.append(
        f'<text x="14" y="{(pad_t + height - pad_b) / 2:.1f}" '
        'text-anchor="middle" font-size="12" '
        f'transform="rotate(-90 14 {(pad_t + height - pad_b) / 2:.1f})">'
        f"{esc(title)} ({esc(unit)})</text>"
    )

    # Data polylines: join only adjacent non-null points.
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for t, v in pts:
        if v is None:
            if len(current) >= 2:
                segments.append(current)
            current = []
        else:
            current.append((sx(t), sy(v)))
    if len(current) >= 2:
        segments.append(current)

    for seg in segments:
        point_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
        parts.append(
            f'<polyline points="{point_str}" fill="none" stroke="#0b57d0" '
            'stroke-width="1.8" stroke-linejoin="round" />'
        )

    for t, v in pts:
        if v is None:
            continue
        parts.append(
            f'<circle cx="{sx(t):.1f}" cy="{sy(v):.1f}" r="2.1" '
            'fill="#0b57d0" />'
        )

    if not values:
        text = "No data"
        if reason:
            text += f" — {reason}"
        parts.append(
            f'<text x="{(pad_l + width - pad_r) / 2:.1f}" '
            f'y="{(pad_t + height - pad_b) / 2:.1f}" text-anchor="middle" '
            f'font-size="13" fill="#a40000">{esc(text)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# report building


def build_report(data: dict, run_dir: Path, json_mtime: float) -> str:
    seed = data.get("seed")
    recordings = data.get("recordings")
    if not isinstance(recordings, list):
        recordings = []

    stats = {"ok": 0, "missing": 0, "stale": 0}
    issues: list[str] = []
    animal_count = 0

    def examine(img: dict, context: str) -> None:
        if img["state"] == "ok":
            stats["ok"] += 1
        elif img["state"] == "stale":
            stats["stale"] += 1
            issues.append(f"Stale image ({context}): {img['rel']}")
        else:
            stats["missing"] += 1
            issues.append(
                f"Missing/invalid image ({context}): "
                f"{img.get('rel') or '(no path)'} — {img['reason']}"
            )

    rec_blocks: list[str] = []
    summary_rows: list[str] = []

    for rec_index, rec in enumerate(recordings):
        if not isinstance(rec, dict):
            continue

        rid = fmt(rec.get("id"))
        status = fmt(rec.get("status"))
        anchor = f"rec-{rec_index + 1}"

        # --- images -------------------------------------------------------
        if rec.get("arena_image"):
            arena_img = load_image(run_dir, rec.get("arena_image"), json_mtime)
            examine(arena_img, f"{rid}: arena")
            arena_html = image_html(arena_img, f"Recording {rid} arena image")
        else:
            arena_img = None
            arena_html = '<p class="muted">No arena image provided.</p>'

        calibration = rec.get("calibration")
        if not isinstance(calibration, dict):
            calibration = {}
        if calibration.get("image"):
            cal_img = load_image(run_dir, calibration.get("image"), json_mtime)
            examine(cal_img, f"{rid}: calibration")
            cal_html = image_html(cal_img, f"Recording {rid} calibration image")
        else:
            cal_img = None
            cal_html = '<p class="muted">No calibration image provided.</p>'

        # --- warnings -----------------------------------------------------
        warnings = rec.get("warnings")
        if not isinstance(warnings, list):
            warnings = []
        warning_html = ""
        if warnings:
            warning_html = (
                '<div class="warnings"><strong>Warnings</strong><ul>'
                + "".join(f"<li>{esc(fmt(w))}</li>" for w in warnings)
                + "</ul></div>"
            )

        # --- recording overview ------------------------------------------
        overview_rows = [
            ("Recording", esc(rid)),
            (
                "Status",
                f'<span class="badge {status_class(status)}">{esc(status)}</span>',
            ),
        ]
        if rec.get("reason"):
            overview_rows.append(("Reason", esc(fmt(rec.get("reason")))))
        if calibration:
            overview_rows.append(
                ("Calibration mm/px", esc(fmt(calibration.get("mm_per_px"))))
            )
            overview_rows.append(
                ("Calibration method", esc(fmt(calibration.get("method"))))
            )
        overview_rows.append(("Global seed", esc(fmt(seed))))

        overview_html = (
            '<table class="kv"><tbody>'
            + "".join(
                f'<tr><th scope="row">{esc(k)}</th><td>{v}</td></tr>'
                for k, v in overview_rows
            )
            + "</tbody></table>"
        )

        # --- stages -------------------------------------------------------
        stages = rec.get("stages")
        if not isinstance(stages, list):
            stages = []
        stage_html = ""
        if stages:
            stage_rows = []
            for st in stages:
                if not isinstance(st, dict):
                    continue
                stage_rows.append(
                    "<tr>"
                    f"<td>{esc(fmt(st.get('phase')))}</td>"
                    f"<td>{esc(fmt(st.get('start_s')))}</td>"
                    f"<td>{esc(fmt(st.get('end_s')))}</td>"
                    "</tr>"
                )
            stage_html = (
                "<h3>Stages</h3>"
                '<div class="table-wrap"><table>'
                "<thead><tr><th>Phase</th><th>Start (s)</th><th>End (s)</th>"
                "</tr></thead>"
                f'<tbody>{"".join(stage_rows)}</tbody></table></div>'
            )

        # --- animals ------------------------------------------------------
        animals = rec.get("animals")
        if not isinstance(animals, list):
            animals = []
        animal_count += len(animals)

        animal_rows = []
        for animal in animals:
            if not isinstance(animal, dict):
                continue
            if animal.get("out_of_training_domain"):
                issues.append(
                    f"{rid} / arena {fmt(animal.get('arena'))}: "
                    "animal outside training domain"
                )
            animal_rows.append(
                "<tr>"
                f"<td>{esc(fmt(animal.get('arena')))}</td>"
                f"<td>{esc(fmt(animal.get('mode')))}</td>"
                f"<td>{esc(fmt(animal.get('reason')))}</td>"
                f"<td>{esc(fmt(animal.get('body_length_px')))}</td>"
                f"<td>{esc(fmt(animal.get('coverage')))}</td>"
                f"<td>{esc(fmt(animal.get('position_rescued')))}</td>"
                f"<td>{esc(fmt(animal.get('contour_coverage')))}</td>"
                f"<td>{esc(fmt(animal.get('axis_coverage')))}</td>"
                f"<td>{esc(fmt(animal.get('out_of_training_domain')))}</td>"
                "</tr>"
            )

        if animal_rows:
            animal_overview = (
                '<h3>Animals overview</h3><div class="table-wrap"><table>'
                "<thead><tr>"
                "<th>Arena</th><th>Mode</th><th>Reason</th>"
                "<th>Body length (px)</th><th>Coverage</th>"
                "<th>Position rescued</th><th>Contour coverage</th>"
                "<th>Axis coverage</th><th>Out of training domain</th>"
                "</tr></thead>"
                f'<tbody>{"".join(animal_rows)}</tbody></table></div>'
            )
        else:
            animal_overview = '<p class="muted">No animal records provided.</p>'

        # --- animal detail sections --------------------------------------
        detail_blocks: list[str] = []
        for animal_index, animal in enumerate(animals):
            if not isinstance(animal, dict):
                continue

            arena = fmt(animal.get("arena"))
            mode = fmt(animal.get("mode"))
            reason = animal.get("reason")

            checks = animal.get("checks")
            if not isinstance(checks, list):
                checks = []
            thumbs = []
            for check_index, check in enumerate(checks[:6]):
                if not isinstance(check, dict):
                    continue
                img = load_image(run_dir, check.get("image"), json_mtime)
                if check.get("image") is not None:
                    examine(
                        img,
                        f"{rid} / arena {arena} / check {check_index + 1}",
                    )
                alt = (
                    f"Overlay frame {fmt(check.get('frame'))} at "
                    f"{fmt(check.get('time_s'))} s"
                )
                thumbs.append(image_html(img, alt, "thumb"))
            if not thumbs:
                thumbs.append(
                    '<p class="muted">No overlay thumbnails provided.</p>'
                )

            series = animal.get("series")
            if not isinstance(series, dict):
                series = {}

            panels = []
            for key, label, unit in METRICS:
                panels.append(
                    '<div class="chart-panel">'
                    + svg_chart(
                        series.get(key), stages, label, unit, reason
                    )
                    + "</div>"
                )

            detail_blocks.append(
                f'<article class="animal" id="{anchor}-animal-{animal_index + 1}">'
                f"<h4>Arena {esc(arena)} — mode {esc(mode)}</h4>"
                '<table class="kv"><tbody>'
                f'<tr><th scope="row">Reason</th><td>{esc(fmt(reason))}</td></tr>'
                "</tbody></table>"
                f"{warning_html}"
                f'<div class="thumbs">{"".join(thumbs)}</div>'
                f'<div class="charts">{"".join(panels)}</div>'
                "</article>"
            )

        if not detail_blocks:
            detail_blocks.append(
                '<p class="muted">No animal details available.</p>'
            )

        overview_animals = [a for a in (rec.get("animals") or []) if isinstance(a,dict)]
        parts = [fmt(a.get("mode")) for a in overview_animals]
        mode_summary = ", ".join(f"{mode} × {parts.count(mode)}" for mode in sorted(set(parts)))
        summary_rows.append(
            f'<tr><th scope="row"><a href="#{anchor}">{esc(rid)}</a></th>'
            f'<td>{esc(status)}</td><td>{len(overview_animals)}</td>'
            f'<td>{esc(mode_summary or "—")}</td></tr>'
        )
        rec_blocks.append(
            f'<section class="recording" id="{anchor}">'
            f"<h2>Recording {esc(rid)} "
            f'<span class="badge {status_class(status)}">{esc(status)}</span></h2>'
            f"{overview_html}"
            f'<div class="image-grid">{arena_html}{cal_html}</div>'
            f"{stage_html}"
            f"{animal_overview}"
            '<h3>Animal detail</h3>'
            f'{"".join(detail_blocks)}'
            "</section>"
        )

    # --- central summary -------------------------------------------------
    issue_items = "".join(f"<li>{esc(i)}</li>" for i in issues)
    if not issue_items:
        issue_items = "<li>No warnings or image problems detected.</li>"

    summary = (
        '<section id="summary" class="summary">'
        "<h2>Quality summary</h2>"
        '<table class="kv"><tbody>'
        f'<tr><th scope="row">Seed</th><td>{esc(fmt(seed))}</td></tr>'
        f'<tr><th scope="row">Recordings</th><td>{len(rec_blocks)}</td></tr>'
        f'<tr><th scope="row">Animals</th><td>{animal_count}</td></tr>'
        f'<tr><th scope="row">Images inlined</th><td>{stats["ok"]}</td></tr>'
        f'<tr><th scope="row">Images missing/invalid</th>'
        f'<td>{stats["missing"]}</td></tr>'
        f'<tr><th scope="row">Images stale</th><td>{stats["stale"]}</td></tr>'
        "</tbody></table>"
        '<h3>Recordings at a glance</h3>'
        '<table><thead><tr><th scope="col">Recording</th><th scope="col">Status</th>'
        '<th scope="col">Arenas</th><th scope="col">Modes</th></tr></thead>'
        f'<tbody>{"".join(summary_rows)}</tbody></table>'
        "<h3>Central warnings and review notes</h3>"
        f'<ul class="issues">{issue_items}</ul>'
        "</section>"
    )


    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Nutus measurement quality report</title>
<style>
:root {{
  --bg: #ffffff;
  --fg: #111111;
  --muted: #4a5568;
  --card: #f7f9fc;
  --border: #b8c2d1;
  --accent: #0b57d0;
  --good-bg: #d9f2df;
  --good-fg: #0b5d1e;
  --warn-bg: #fff1c2;
  --warn-fg: #6b4a00;
  --bad-bg: #ffd9d6;
  --bad-fg: #8b0000;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0f1216;
    --fg: #e8eaed;
    --muted: #aab4c0;
    --card: #181d24;
    --border: #3a4452;
    --accent: #8ab4f8;
    --good-bg: #103d1c;
    --good-fg: #a6f0b8;
    --warn-bg: #3d3100;
    --warn-fg: #ffe28a;
    --bad-bg: #4a1412;
    --bad-fg: #ffb4ad;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 0 16px 48px;
  background: var(--bg);
  color: var(--fg);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
}}
header, main {{ max-width: 1200px; margin: 0 auto; }}
header {{ padding: 24px 0 8px; }}
h1 {{ font-size: 1.9rem; margin: 0 0 4px; }}
h2 {{ font-size: 1.45rem; margin: 32px 0 12px; padding-bottom: 6px; border-bottom: 2px solid var(--border); }}
h3 {{ font-size: 1.15rem; margin: 24px 0 10px; }}
h4 {{ font-size: 1rem; margin: 18px 0 8px; }}
p {{ margin: 8px 0; }}
.muted {{ color: var(--muted); }}
.badge {{
  display: inline-block;
  padding: 1px 8px;
  border-radius: 10px;
  font-size: 0.8rem;
  font-weight: 700;
  vertical-align: middle;
  border: 1px solid transparent;
}}
.badge.good {{ background: var(--good-bg); color: var(--good-fg); }}
.badge.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
.badge.bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
.badge.stale {{ background: var(--warn-bg); color: var(--warn-fg); border-color: var(--warn-fg); }}
.summary, .recording {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  margin: 24px 0;
}}
.table-wrap {{ overflow-x: auto; margin: 10px 0; }}
table {{
  border-collapse: collapse;
  width: 100%;
  min-width: 520px;
  background: var(--bg);
}}
th, td {{
  border: 1px solid var(--border);
  padding: 6px 9px;
  text-align: left;
  vertical-align: top;
}}
thead th {{ background: var(--card); }}
table.kv {{ min-width: 0; }}
table.kv th {{ width: 34%; white-space: nowrap; }}
.warnings {{
  border-left: 5px solid var(--warn-fg);
  background: var(--warn-bg);
  color: var(--warn-fg);
  padding: 8px 12px;
  margin: 10px 0;
  border-radius: 4px;
}}
.warnings ul, ul.issues {{ margin: 6px 0; padding-left: 22px; }}
ul.issues li {{ margin: 3px 0; }}
.image-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 14px;
  margin: 12px 0;
}}
figure {{ margin: 0; }}
figure img {{
  display: block;
  max-width: 100%;
  height: auto;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: #fff;
}}
figcaption {{ font-size: 0.85rem; color: var(--muted); margin-top: 4px; }}
.missing-img {{
  border: 2px dashed var(--bad-fg);
  background: var(--bad-bg);
  color: var(--bad-fg);
  border-radius: 6px;
  padding: 18px;
  font-weight: 600;
  min-height: 90px;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
}}
.thumbs {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 12px;
  margin: 10px 0;
}}
.thumbs figure img {{ width: 100%; }}
.charts {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 14px;
  margin-top: 12px;
}}
.chart-panel {{
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px;
  overflow: hidden;
}}
.chart-panel svg {{ display: block; width: 100%; height: auto; }}
.animal {{
  border-top: 1px solid var(--border);
  padding-top: 10px;
  margin-top: 18px;
}}
@media (max-width: 560px) {{
  body {{ padding: 0 8px 32px; }}
  .summary, .recording {{ padding: 10px; }}
}}
</style>
</head>
<body>
<header>
  <h1>Nutus measurement quality report</h1>
  <p class="muted">Standalone offline report.</p>
</header>
<main>
{summary}
{"".join(rec_blocks)}
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# public API


def render(run_dir: Path) -> Path:
    """Generate report.html inside *run_dir* and return its path."""
    run_dir = Path(run_dir).resolve()
    input_path = run_dir / INPUT_NAME

    if not input_path.is_file():
        raise FileNotFoundError(f"{INPUT_NAME} not found in {run_dir}")

    json_mtime = input_path.stat().st_mtime
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"{INPUT_NAME} must contain a JSON object")

    report_html = build_report(data, run_dir, json_mtime)
    output_path = run_dir / OUTPUT_NAME
    atomic_write(output_path, report_html)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an offline HTML report from report_input.json and local PNGs."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="Directory containing report_input.json and prebuilt PNG images.",
    )
    args = parser.parse_args(argv)

    try:
        output = render(args.run_dir)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
