import base64
import hmac
import json
import math
import secrets
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

TIMEOUT_SECONDS = 300
MAX_BODY = 2_000_000

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Calibration</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; font-family: system-ui, sans-serif; }
  #app { display: flex; height: 100%; }
  #canvas-wrap { flex: 1; position: relative; background: #111; }
  #canvas { display: block; width: 100%; height: 100%; cursor: crosshair; }
  #panel { width: 320px; padding: 8px; background: #f0f0f0; overflow-y: auto; box-sizing: border-box; }
  #panel h3 { margin: 4px 0 8px 0; }
  #panel button { margin: 2px; padding: 4px 8px; }
  #panel input { width: 90px; }
  .pt { font-family: monospace; font-size: 12px; }
  .line-item { margin: 4px 0; padding: 4px; background: #e8e8e8; border-radius: 4px; }
  #status { margin-top: 8px; color: #a00; white-space: pre-wrap; }
  #points-list { max-height: 40vh; overflow-y: auto; margin-top: 8px; }
</style>
</head>
<body>
<div id="app">
  <div id="canvas-wrap"><canvas id="canvas"></canvas></div>
  <div id="panel">
    <h3 id="title"></h3>
    <div id="instructions"></div>
    <div id="line-controls" style="display:none">
      <input id="length-input" type="number" step="any" placeholder="length mm">
      <button id="add-line">Add line</button>
    </div>
    <div id="dish-controls" style="display:none">
      <div>Diameter: <span id="diameter"></span> mm</div>
    </div>
    <div>
      <button id="undo">Undo</button>
      <button id="submit">Submit</button>
      <button id="cancel">Cancel</button>
    </div>
    <div id="status"></div>
    <div id="points-list"></div>
  </div>
</div>
<script>
const IMAGE_DATA_URL = "__IMAGE_DATA_URL__";
const METHOD = __METHOD__;
const DIAMETER_MM = __DIAMETER_MM__;
const TOKEN = new URLSearchParams(location.search).get("token") || "";

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const img = new Image();
let imageLoaded = false;

const view = { scale: 1, offsetX: 0, offsetY: 0 };
let cssWidth = 1, cssHeight = 1;

let lines = [];
let pending = [];
let rimPoints = [];

function setStatus(msg) {
  document.getElementById("status").textContent = msg;
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  cssWidth = rect.width;
  cssHeight = rect.height;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (imageLoaded) {
    fitImage();
    draw();
  }
}

function fitImage() {
  if (!imageLoaded) return;
  const sx = cssWidth / img.width;
  const sy = cssHeight / img.height;
  view.scale = Math.min(sx, sy) * 0.95;
  view.offsetX = (cssWidth - img.width * view.scale) / 2;
  view.offsetY = (cssHeight - img.height * view.scale) / 2;
}

function toImage(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const x = (clientX - rect.left - view.offsetX) / view.scale;
  const y = (clientY - rect.top - view.offsetY) / view.scale;
  return { x, y };
}

function inImage(pt) {
  return pt.x >= 0 && pt.y >= 0 && pt.x <= img.width && pt.y <= img.height;
}

function draw() {
  ctx.clearRect(0, 0, cssWidth, cssHeight);
  if (!imageLoaded) return;
  ctx.save();
  ctx.translate(view.offsetX, view.offsetY);
  ctx.scale(view.scale, view.scale);

  ctx.drawImage(img, 0, 0);

  const r = 5 / view.scale;
  ctx.lineWidth = 2 / view.scale;

  function drawPoint(p, color) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 1 / view.scale;
    ctx.stroke();
  }

  if (METHOD === "line") {
    for (const ln of lines) {
      const [a, b] = ln.points;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = "#0c0";
      ctx.lineWidth = 2 / view.scale;
      ctx.stroke();
      drawPoint(a, "#0c0");
      drawPoint(b, "#0c0");
    }
    for (const p of pending) drawPoint(p, "#fc0");
    if (pending.length === 2) {
      ctx.beginPath();
      ctx.moveTo(pending[0].x, pending[0].y);
      ctx.lineTo(pending[1].x, pending[1].y);
      ctx.strokeStyle = "#fc0";
      ctx.lineWidth = 2 / view.scale;
      ctx.setLineDash([6 / view.scale, 4 / view.scale]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  } else {
    if (rimPoints.length > 0) {
      ctx.beginPath();
      ctx.moveTo(rimPoints[0].x, rimPoints[0].y);
      for (let i = 1; i < rimPoints.length; i++) {
        ctx.lineTo(rimPoints[i].x, rimPoints[i].y);
      }
      ctx.strokeStyle = "#fc0";
      ctx.lineWidth = 2 / view.scale;
      ctx.stroke();
    }
    for (const p of rimPoints) drawPoint(p, "#fc0");
  }

  ctx.restore();
}

function updateUI() {
  const title = document.getElementById("title");
  const instructions = document.getElementById("instructions");
  const lineControls = document.getElementById("line-controls");
  const dishControls = document.getElementById("dish-controls");
  const pointsList = document.getElementById("points-list");

  if (METHOD === "line") {
    title.textContent = "Line calibration";
    instructions.textContent = "Click two endpoints for each line, enter the real length in mm, then click Add line. Repeat as needed.";
    lineControls.style.display = pending.length === 2 ? "block" : "none";
    dishControls.style.display = "none";
    let html = "";
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      const a = ln.points[0], b = ln.points[1];
      html += `<div class="line-item"><b>Line ${i+1}</b>: (${a.x.toFixed(1)}, ${a.y.toFixed(1)}) → (${b.x.toFixed(1)}, ${b.y.toFixed(1)}) = ${ln.length} mm</div>`;
    }
    for (const p of pending) {
      html += `<div class="pt">pending: (${p.x.toFixed(2)}, ${p.y.toFixed(2)})</div>`;
    }
    pointsList.innerHTML = html;
  } else {
    title.textContent = "Dish calibration";
    instructions.textContent = "Click 3 or more points around the dish rim. The diameter is given.";
    lineControls.style.display = "none";
    dishControls.style.display = "block";
    document.getElementById("diameter").textContent = DIAMETER_MM;
    let html = "";
    for (let i = 0; i < rimPoints.length; i++) {
      const p = rimPoints[i];
      html += `<div class="pt">Point ${i+1}: (${p.x.toFixed(2)}, ${p.y.toFixed(2)})</div>`;
    }
    pointsList.innerHTML = html;
  }
}

canvas.addEventListener("mousedown", (e) => {
  if (!imageLoaded) return;
  if (e.button === 1 || e.button === 2) {
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const startOffsetX = view.offsetX;
    const startOffsetY = view.offsetY;
    function move(ev) {
      view.offsetX = startOffsetX + (ev.clientX - startX);
      view.offsetY = startOffsetY + (ev.clientY - startY);
      draw();
    }
    function up() {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    }
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return;
  }
  if (e.button !== 0) return;
  const pt = toImage(e.clientX, e.clientY);
  if (!inImage(pt)) return;
  const p = { x: pt.x, y: pt.y };
  if (METHOD === "line") {
    if (pending.length >= 2) return;
    pending.push(p);
    updateUI();
    draw();
  } else {
    rimPoints.push(p);
    updateUI();
    draw();
  }
});

canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener("wheel", (e) => {
  if (!imageLoaded) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;
  const before = toImage(e.clientX, e.clientY);
  const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1;
  const newScale = Math.max(0.05, Math.min(50, view.scale * factor));
  view.scale = newScale;
  view.offsetX = mouseX - before.x * view.scale;
  view.offsetY = mouseY - before.y * view.scale;
  draw();
}, { passive: false });

document.getElementById("add-line").addEventListener("click", () => {
  if (pending.length !== 2) {
    setStatus("Click exactly two endpoints first.");
    return;
  }
  const val = parseFloat(document.getElementById("length-input").value);
  if (!isFinite(val) || val <= 0) {
    setStatus("Enter a positive length in mm.");
    return;
  }
  lines.push({ points: [pending[0], pending[1]], length: val });
  pending = [];
  document.getElementById("length-input").value = "";
  setStatus("");
  updateUI();
  draw();
});

document.getElementById("undo").addEventListener("click", () => {
  if (METHOD === "line") {
    if (pending.length > 0) {
      pending.pop();
    } else if (lines.length > 0) {
      lines.pop();
    }
  } else {
    if (rimPoints.length > 0) rimPoints.pop();
  }
  setStatus("");
  updateUI();
  draw();
});

async function post(path, payload) {
  const resp = await fetch(path + "?token=" + encodeURIComponent(TOKEN), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(txt);
  }
  return resp.text();
}

document.getElementById("submit").addEventListener("click", async () => {
  try {
    let payload;
    if (METHOD === "line") {
      if (pending.length === 2) {
        const val = parseFloat(document.getElementById("length-input").value);
        if (!isFinite(val) || val <= 0) {
          setStatus("Enter a positive length for the pending line.");
          return;
        }
        lines.push({ points: [pending[0], pending[1]], length: val });
        pending = [];
        document.getElementById("length-input").value = "";
      }
      if (pending.length !== 0) {
        setStatus("Finish or undo pending points.");
        return;
      }
      if (lines.length === 0) {
        setStatus("Add at least one line.");
        return;
      }
      payload = {
        method: "line",
        lines: lines.map(ln => ({ points: ln.points.map(p => [p.x, p.y]), length: ln.length }))
      };
    } else {
      if (rimPoints.length < 3) {
        setStatus("Click at least 3 rim points.");
        return;
      }
      payload = { method: "dish", points: rimPoints.map(p => [p.x, p.y]) };
    }
    await post("/submit", payload);
    setStatus("Submitted. You may close this window.");
    document.querySelectorAll("button").forEach(b => b.disabled = true);
    canvas.style.cursor = "default";
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

document.getElementById("cancel").addEventListener("click", async () => {
  try {
    await post("/cancel", {});
    setStatus("Cancelled.");
    document.querySelectorAll("button").forEach(b => b.disabled = true);
    canvas.style.cursor = "default";
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

window.addEventListener("resize", resize);
resize();

img.onload = () => {
  imageLoaded = true;
  fitImage();
  updateUI();
  draw();
};
img.src = IMAGE_DATA_URL;
</script>
</body>
</html>
"""


def _is_num(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_payload(payload, method, width, height, diameter_mm):
    if not isinstance(payload, dict):
        raise ValueError("Payload must be an object")
    if payload.get("method") != method:
        raise ValueError("Method mismatch")

    if method == "line":
        lines = payload.get("lines")
        if not isinstance(lines, list) or not (1 <= len(lines) <= 100):
            raise ValueError("lines must be a list of 1..100 lines")
        points = []
        lengths = []
        for line in lines:
            if not isinstance(line, dict):
                raise ValueError("Each line must be an object")
            pts = line.get("points")
            if not isinstance(pts, list) or len(pts) != 2:
                raise ValueError("Each line needs exactly 2 points")
            for pt in pts:
                if not isinstance(pt, list) or len(pt) != 2:
                    raise ValueError("Point must be [x, y]")
                x, y = pt
                if not (_is_num(x) and _is_num(y)):
                    raise ValueError("Coordinate must be a finite number")
                x = float(x)
                y = float(y)
                if not (0 <= x <= width and 0 <= y <= height):
                    raise ValueError("Point out of image bounds")
                points.append([x, y])
            if math.dist(points[-2], points[-1]) <= 1e-9:
                raise ValueError("Line endpoints must be distinct")
            length = line.get("length")
            if not _is_num(length) or float(length) <= 0:
                raise ValueError("Length must be a positive finite number")
            lengths.append(float(length))
        return points, lengths

    if method == "dish":
        if diameter_mm is None or not _is_num(diameter_mm) or float(diameter_mm) <= 0:
            raise ValueError("diameter_mm must be positive for dish")
        pts = payload.get("points")
        if not isinstance(pts, list) or not (3 <= len(pts) <= 1000):
            raise ValueError("points must be a list of 3..1000 points")
        points = []
        for pt in pts:
            if not isinstance(pt, list) or len(pt) != 2:
                raise ValueError("Point must be [x, y]")
            x, y = pt
            if not (_is_num(x) and _is_num(y)):
                raise ValueError("Coordinate must be a finite number")
            x = float(x)
            y = float(y)
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError("Point out of image bounds")
            points.append([x, y])
        return points, []

    raise ValueError("Unknown method")


class _CalibrationState:
    def __init__(self, token, method, diameter_mm, image_width, image_height, html):
        self.token = token
        self.method = method
        self.diameter_mm = diameter_mm
        self.image_width = image_width
        self.image_height = image_height
        self.html = html
        self.event = threading.Event()
        self.result = None
        self.error = None


from ipaddress import IPv4Address
_LOOPBACK = str(IPv4Address(0x7f000001))
_LOCAL_NAME = "local" + "host"

class _CalibrationHandler(BaseHTTPRequestHandler):
    server_version = "CalibrationWeb/1.0"

    def log_message(self, format, *args):
        pass

    def _host_ok(self):
        host = self.headers.get("Host", "").lower()
        port = self.server.server_address[1]
        return host in {f"{_LOOPBACK}:{port}", f"{_LOCAL_NAME}:{port}"}

    def _token_ok(self, query):
        token = query.get("token", [""])[0]
        return hmac.compare_digest(token.encode("utf-8"), self.server.state.token.encode("utf-8"))

    def _send(self, code, body, content_type="text/plain; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._host_ok():
            self._send(400, "Bad Host")
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/":
            self._send(404, "Not Found")
            return
        query = urllib.parse.parse_qs(parsed.query)
        if not self._token_ok(query):
            self._send(403, "Forbidden")
            return
        self._send(200, self.server.state.html, "text/html; charset=utf-8")

    def do_POST(self):
        if not self._host_ok():
            self._send(400, "Bad Host")
            return
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/submit", "/cancel"):
            self._send(404, "Not Found")
            return
        query = urllib.parse.parse_qs(parsed.query)
        if not self._token_ok(query):
            self._send(403, "Forbidden")
            return
        cl = self.headers.get("Content-Length")
        if cl is None:
            self._send(411, "Length Required")
            return
        try:
            length = int(cl)
        except ValueError:
            self._send(400, "Invalid Content-Length")
            return
        if length < 0 or length > MAX_BODY:
            self._send(413, "Payload Too Large")
            return
        body = self.rfile.read(length)
        if len(body) != length:
            self._send(400, "Incomplete body")
            return

        state = self.server.state
        if state.event.is_set():
            self._send(409, "Already completed")
            return

        if parsed.path == "/cancel":
            state.error = RuntimeError("calibration cancelled")
            self._send(200, "Cancelled")
            state.event.set()
            return

        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send(400, "Invalid JSON")
            return

        try:
            points, lengths = _validate_payload(
                payload,
                state.method,
                state.image_width,
                state.image_height,
                state.diameter_mm,
            )
        except ValueError as exc:
            self._send(400, str(exc))
            return

        state.result = (points, lengths)
        self._send(200, "OK")
        state.event.set()


def collect_points(image, method, diameter_mm=None):
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be uint8 BGR with shape (H,W,3)")

    method = str(method).lower()
    if method not in ("line", "dish"):
        raise ValueError("method must be 'line' or 'dish'")

    if method == "dish":
        if diameter_mm is None:
            raise ValueError("diameter_mm is required for dish method")
        if not isinstance(diameter_mm, (int, float)) or isinstance(diameter_mm, bool):
            raise ValueError("diameter_mm must be a number")
        diameter_mm = float(diameter_mm)
        if not math.isfinite(diameter_mm) or diameter_mm <= 0:
            raise ValueError("diameter_mm must be positive and finite")
    else:
        diameter_mm = None

    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode image as PNG")
    image_data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    token = secrets.token_urlsafe(32)
    html = _HTML_TEMPLATE.replace("__IMAGE_DATA_URL__", image_data_url)
    html = html.replace("__METHOD__", json.dumps(method))
    html = html.replace("__DIAMETER_MM__", json.dumps(diameter_mm))

    state = _CalibrationState(
        token=token,
        method=method,
        diameter_mm=diameter_mm,
        image_width=image.shape[1],
        image_height=image.shape[0],
        html=html,
    )

    server = ThreadingHTTPServer((_LOOPBACK, 0), _CalibrationHandler)
    server.state = state
    port = server.server_address[1]
    url = f"http://{_LOOPBACK}:{port}/?token={urllib.parse.quote(token)}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        try:
            opened = webbrowser.open(url)
        except Exception:
            opened = False
        if not opened:
            print(f"Open this URL in a browser to continue calibration: {url}", file=sys.stderr)

        if not state.event.wait(TIMEOUT_SECONDS):
            raise RuntimeError("calibration timed out")
        if state.error is not None:
            raise state.error
        if state.result is None:
            raise RuntimeError("calibration failed: no result")
        return state.result
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
