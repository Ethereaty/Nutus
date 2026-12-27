'use strict';
const $ = (id) => document.getElementById(id),
  show = (id, yes) => ($(id).hidden = !yes),
  text = (id, t) => ($(id).textContent = t);
const glyphs = {
  open: 'M3 8V5h7l2 3h9v12H3z M12 18v-7m-3 3 3-3 3 3',
  folder: 'M2 8V5h8l2 3h9v3H5l-3 9z M2 20h17l3-9',
  moon: 'M20 15A9 9 0 0 1 9 3a9 9 0 1 0 11 12Z',
  sun: 'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1 M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0',
  film: 'M3 4h18v16H3z M7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4',
  pointer: 'M5 3l15 10-7 1-4 7z',
  circle: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
  ellipse: 'M22 12a10 7 0 1 1-20 0 10 7 0 1 1 20 0',
  rect: 'M3 5H21V19H3Z',
  poly: 'M3 8l10-6 9 8-4 11-15-4Z',
  ruler: 'M2 16 16 2l6 6L8 22z M6 12l3 3m1-7 2 2m1-5 3 3',
  body: 'M3 16Q6 5 12 12T21 8M3 13v6m18-14v6',
  undo: 'M4 10h10a6 6 0 0 1 0 12M9 5l-5 5 5 5',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  focus: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  play: 'M7 4 20 12 7 20Z',
  pause: 'M8 5v14m8-14v14',
  prev: 'M5 5v14M19 5 8 12l11 7Z',
  next: 'M19 5v14M5 5l11 7-11 7Z',
  down: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  edit: 'M4 16 17 3l4 4L8 20H4ZM14 6l4 4',
  db: 'M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 1 0 16 0V6M4 12a8 3 0 1 0 16 0',
  x: 'M6 6l12 12M6 18 18 6',
  photo: 'M3 4h18v16H3z M3 16l5-5 5 5 4-4 4 4M16 8h.1',
};
function icon(el, k) {
  el.querySelector('svg')?.remove();
  el.insertAdjacentHTML(
    'afterbegin',
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="' +
      glyphs[k] +
      '"/></svg>',
  );
}
document.querySelectorAll('[data-icon]').forEach((e) => {
  icon(e, e.dataset.icon);
  if (e.title) e.setAttribute('aria-label', e.title);
});
const token = location.hash.slice(1) || sessionStorage.nutus;
if (token) sessionStorage.nutus = token;
history.replaceState({}, '', '/');
let state = {},
  video = null,
  editing = true,
  areas = [],
  sel = 0,
  bg = '',
  current = 0,
  frameTime = 0,
  bitmap = null,
  layer = null,
  rows = [],
  tool = 'select',
  draft = [],
  drag = null,
  undo = [],
  camera = { x: 0, y: 0, z: 1 },
  playing = false,
  serial = 0,
  timer,
  toastTimer,
  fetching = false,
  wanted = null;
const active = () => areas[sel],
  scale = () => Number($('scale').value),
  last = () => Math.max(0, (!editing ? state.summary.frames : video.frames) - 1);
const cn = { polygon: 'Polygon', circle: 'Circle', ellipse: 'Ellipse' };
const fields = [
  null,
  ['Area', 'mm²', 'Area of the segmented animal'],
  ['Relative depth', '', 'Deepest indentation ÷ hull diameter'],
  ['Chord / arc', '', 'Endpoint distance ÷ midline length'],
  ['Centroid X', 'mm', 'Horizontal position'],
  ['Centroid Y', 'mm', 'Vertical position'],
];
const fmt = (x, d = 3) => (x == null ? '—' : x.toFixed(d));
function error(e) {
  if ($('modal').open) $('modal').close();
  text('error', e.message || String(e));
  show('error', true);
}
function toast(t) {
  clearTimeout(toastTimer);
  text('toast', t);
  show('toast', true);
  toastTimer = setTimeout(() => show('toast', false), 3500);
}
window.onunhandledrejection = (e) => error(e.reason);
async function api(action, payload = {}, raw = false) {
  const r = await fetch('/api/' + action, {
    method: 'POST',
    headers: { 'X-Nutus': token, 'Content-Type': 'application/json' },
    body: JSON.stringify({ key: video?.key, ...payload }),
  });
  if (!r.ok)
    throw Error(
      r.status === 403 ? 'This session has expired. Reopen Nutus Studio.' : (await r.json()).error,
    );
  return raw ? r : r.json();
}
function dialog(title, html) {
  stop();
  text('title', title);
  $('content').innerHTML = html;
  $('modal').showModal();
}
function saveFile(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
function chooseFile(background = false) {
  dialog(
    background ? 'Choose a background' : 'Open video',
    '<p>' +
      (background
        ? 'Select a matching .npy file with the same dimensions as the video and luminance values from 0 to 1023.'
        : 'Choose a video on this computer or paste its full path. Nutus leaves the original file untouched.') +
      '</p><input id="path" aria-label="Full file path" placeholder="Full file path"><div class="line"><button id="browse">Browse…</button><button class="primary" id="accept">Open</button></div>',
  );
  $('browse').onclick = async () => {
    const picker = window.webkit?.messageHandlers?.pickFile;
    if (picker) {
      picker.postMessage(background ? 'background' : 'video');
      return;
    }
    let r = await api('choose');
    if (r.path) {
      $('path').value = r.path;
      $('accept').click();
    }
  };
  $('path').onkeydown = (e) => {
    if (e.key === 'Enter') $('accept').click();
  };
  $('accept').onclick = async () => {
    let p = $('path')
      .value.trim()
      .replace(/^["']|["']$/g, '');
    if (!p) return;
    if (background) {
      bg = p;
      refreshSettings();
    } else await loadState(await api('open', { path: p }));
    $('modal').close();
  };
}
window.pickedFile = (path) => {
  if ($('modal').open && $('path') && path) {
    $('path').value = path;
    $('accept').click();
  }
};
$('open').onclick = $('new').onclick = () => chooseFile();
$('background').onclick = () => chooseFile(true);
$('clearBG').onclick = () => {
  bg = '';
  refreshSettings();
};
$('folder').onclick = () => api('folder');
$('demo').onclick = async () => loadState(await api('demo'));
$('history').onclick = async () => {
  const data = await api('history');
  dialog(
    'Runs',
    '<p>Completed runs stay on this computer. Keep each source video in its original location to review overlays.</p>',
  );
  if (!data.length) $('content').append('No completed runs yet.');
  data.forEach((r) => {
    let b = document.createElement('button');
    b.className = 'run-row';
    b.textContent = r.name;
    let note = document.createElement('small');
    note.textContent =
      r.id.slice(0, 15) +
      ' · ' +
      (r.preview ? 'Preview' : 'Full run') +
      ' · ' +
      r.count +
      (r.count === 1 ? ' arena · ' : ' arenas · ') +
      r.frames +
      ' frames';
    b.append(note);
    b.onclick = async () => {
      await loadState(await api('history-open', { id: r.id }));
      $('modal').close();
    };
    $('content').append(b);
  });
};
$('guide').onclick = () =>
  dialog(
    'Getting started',
    '<b>1. Calibrate the video</b><p>Enter a scale in mm/px or draw a line across a known distance in the same imaging plane. Check the scale whenever you change cameras or magnification.</p><b>2. Draw one arena per animal</b><p>Drag to draw a circle, ellipse or rectangle. For an irregular boundary, click each corner and press Enter. Keep arenas separate. Measure the animal when extended.</p><b>3. Check the first 60 frames</b><p>Preview uses portable tracking. If the animal is shorter than 192 pixels, only positions are available. An aligned empty arena helps when the animal stays still or touches the rim.</p><b>4. Review a frame</b><p>Click the trace to inspect a frame. Dusty rose marks the outline, pale gold marks the midline, and a white dot marks the centroid. Use the arrow keys to step, Space to play and the scroll wheel to zoom. Hold Space and drag to pan. Playback speed depends on your computer. Measurements use source timestamps.</p><b>5. Check head and tail tips</b><p>Open Edit midline &amp; tips. Choose which end is the head, or click Place H &amp; T and mark the two visible tips. Drag markers to refine them. Press X to swap head and tail. Confirm a suggested frame to pin it. Mark unclear stops matching across that frame. Estimates follow the midline and may drift. Drag either tip to recompute the midpoints of paired sides. Drag the gold line or select Edit curve to adjust the bend. Use Trace H → T to draw the whole curve. Delete removes the selected interior point. Enter saves a keyframe and Esc cancels the draft. Use Follow animal (F) to center the view. Neighbors shows the previous and next frame while paused. Click either image to inspect it. Confirm &amp; next (C) pins the current suggestion and advances one frame. Review (R) visits frames that need a check. Unmarked (G) jumps to the start of each gap. Compare original midline shows the old path dashed. Use Edited midlines CSV to export the corrected path.</p><b>6. Export the data</b><p>Blank entries mean missing data. Relative depth is the deepest indentation divided by the convex hull diameter. It is a geometric ratio, not a probability. Midline endpoints do not identify the head and tail.</p>',
  );
function theme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  icon($('theme'), dark ? 'sun' : 'moon');
  localStorage.nutusTheme = dark ? 'dark' : 'light';
  if (video) {
    draw();
    drawChart();
  }
}
$('theme').onclick = () => theme(!document.documentElement.classList.contains('dark'));
$('work').onclick = () => window.scrollTo({ top: 0, behavior: 'smooth' });

function stop() {
  const paused = playing;
  playing = false;
  if (paused) tips.refreshNeighbors();
  icon($('play'), 'play');
}
let beforeFollow = null;
function endFollow(restore = false) {
  if (restore && beforeFollow) camera = beforeFollow;
  beforeFollow = null;
  $('followBody').setAttribute('aria-pressed', 'false');
}
function centerAnimal(fit = false) {
  if (!layer) return false;
  const points = layer.contours?.flat() || [];
  if (!points.length && layer.x == null) return false;
  if (points.length) {
    const [l, t, r, b] = bounds({ shape: 'polygon', vertices: points });
    camera.x = (l + r) / 2;
    camera.y = (t + b) / 2;
    if (fit)
      camera.z = Math.max(
        1,
        Math.min(
          32,
          (0.68 *
            Math.min(
              $('image').clientWidth / Math.max(r - l, 1),
              $('image').clientHeight / Math.max(b - t, 1),
            )) /
            base(),
        ),
      );
  } else {
    camera.x = layer.x;
    camera.y = layer.y;
    if (fit) camera.z = Math.max(camera.z, 3);
  }
  return true;
}
$('followBody').onclick = () => {
  if (beforeFollow) endFollow(true);
  else {
    const original = { ...camera };
    if (!centerAnimal(true)) return toast('No position on this frame. Try another frame.');
    beforeFollow = original;
    $('followBody').setAttribute('aria-pressed', 'true');
  }
  draw();
};
function resetCamera() {
  endFollow();
  camera = { x: video.width / 2, y: video.height / 2, z: 1 };
}
function bounds(a) {
  if (a.shape === 'polygon') {
    const x = a.vertices.map((p) => p[0]),
      y = a.vertices.map((p) => p[1]);
    return [Math.min(...x), Math.min(...y), Math.max(...x), Math.max(...y)];
  }
  const [x, y, r, s] = a.ellipse;
  return [x - r, y - s, x + r, y + s];
}
function fitRegion() {
  endFollow();
  if (!active()) return;
  const [x, y, r, s] = bounds(active()),
    v = $('image'),
    b = base();
  camera = {
    x: (x + r) / 2,
    y: (y + s) / 2,
    z: Math.max(
      1,
      Math.min(25, (0.9 * Math.min(v.clientWidth / (r - x), v.clientHeight / (s - y))) / b),
    ),
  };
  draw();
}
async function loadState(data) {
  tips.close();
  stop();
  serial++;
  state = data;
  video = data.video;
  rows = [];
  layer = null;
  bitmap?.close();
  bitmap = null;
  wanted = null;
  show('error', false);
  show('demo', data.demo);
  show('type', !!video);
  show('layout', !!video);
  show('empty', !video);
  text('outPath', 'Local workspace');
  $('outPath').title = data.root;
  if (!video) {
    text('name', 'New analysis');
    return;
  }
  let c = data.config;
  areas = structuredClone(c.arenas || []);
  sel = 0;
  undo = [];
  bg = c.background || '';
  $('scale').value = c.scale || '';
  $('purpose').value = c.purpose || 'shape';
  text('name', c.demo ? 'Flatworm in motion' : video.name);
  $('name').title = video.name;
  text(
    'spec',
    video.width +
      ' × ' +
      video.height +
      ' · ' +
      fmt(video.fps, 2) +
      ' fps · ' +
      video.codec.toUpperCase(),
  );
  current = 0;
  resetCamera();
  await mode(!data.summary);
  if (data.busy) watch();
}
async function mode(edit) {
  tips.close();
  stop();
  editing = edit;
  show('settings', edit);
  show('editTools', edit);
  show('tips', edit);
  show('chartBox', !edit);
  show('results', !edit);
  show('viewTools', !edit);
  show('back', !!state.summary);
  let c = state.config;
  text('type', edit ? 'Setup' : state.summary.preview ? 'Preview' : c.demo ? 'Example' : 'Complete');
  warning();
  $('timeline').max = $('frame').max = last();
  text('count', '/ ' + (video.estimated && edit ? '≈' : '') + last());
  current = Math.min(current, last());
  if (edit) {
    rows = [];
    layer = null;
    setTool(areas.length ? 'select' : 'circle');
    refreshSettings();
    resetCamera();
    requestFrame(current);
  } else {
    areas = structuredClone(c.arenas);
    sel = Math.max(0, Math.min(sel, areas.length - 1));
    $('region').replaceChildren(...areas.map((a, i) => new Option(a.id + ' · ' + cn[a.shape], i)));
    $('region').value = sel;
    const shape = c.purpose === 'shape',
      outline = c.purpose !== 'position';
    $('metric').replaceChildren(
      ...(shape ? [2, 3, 1, 4, 5] : outline ? [2, 1, 4, 5] : [4, 5]).map(
        (k) => new Option(fields[k][0], k),
      ),
    );
    $('showAxis').parentNode.hidden = !shape;
    $('showMask').parentNode.hidden = !outline;
    show('full', state.summary.preview);
    if (c.demo && c.focus) {
      const [x, y, width] = c.focus;
      camera = {
        x,
        y,
        z: Math.max(
          1,
          Math.min($('image').clientWidth / width, $('image').clientHeight / (width * 0.47)) / base(),
        ),
      };
    }
    await region();
  }
}
$('edit').onclick = () => mode(true);
$('back').onclick = () => loadState(state);
async function region() {
  tips.close();
  const name = active().id;
  const stats = state.summary.arenas[sel],
    n = state.summary.frames;
  text('totals', n + ' frames · ' + (state.summary.preview ? 'Preview' : 'Full run'));
  $('coverage').replaceChildren();
  for (const [title, x] of [
    ['Position', stats.positions],
    ['Mask', stats.masks],
    ['Midline', state.config.purpose === 'shape' ? stats.axes : null],
  ]) {
    let div = document.createElement('div');
    div.innerHTML =
      '<div class="stat"><span>' +
      title +
      '</span><b>' +
      (x == null ? 'Skipped' : x + ' / ' + n + ' ' + ((100 * x) / n).toFixed(1) + '%') +
      '</b></div>' +
      (x == null
        ? ''
        : '<div class="meter"><div class="' +
          (x < n ? 'partial' : '') +
          '" style="width:' +
          (100 * x) / n +
          '%"></div></div>');
    $('coverage').append(div);
  }
  rows = [];
  layer = null;
  draw();
  const s = await api('series', { arena: name });
  if (editing || active()?.id !== name) return;
  rows = s;
  requestFrame(current);
  tips.restore();
  drawChart();
}
$('region').onchange = () => {
  sel = +$('region').value;
  stop();
  resetCamera();
  region();
};
function requestFrame(n) {
  if (tips.locked()) {
    stop();
    toast('Finish the edit or press Esc before changing frames.');
    $('frame').value = $('timeline').value = current;
    return;
  }
  if (!video) return;
  wanted = Math.max(0, Math.min(last(), Math.round(n)));
  if (!fetching) pump();
}
async function pump() {
  fetching = true;
  try {
    while (wanted !== null) {
      const n = wanted,
        id = serial,
        edit = editing,
        name = active()?.id;
      wanted = null;
      const [response, ov] = await Promise.all([
        api('frame', { frame: n }, true),
        edit ? null : api('overlay', { arena: name, frame: n, ghosts: tips.ghosts() }),
      ]);
      const img = await createImageBitmap(await response.blob());
      if (id !== serial || editing !== edit || (!edit && name !== active()?.id)) {
        img.close();
        continue;
      }
      bitmap?.close();
      bitmap = img;
      layer = ov;
      current = n;
      if (beforeFollow && !edit) centerAnimal();
      frameTime = +response.headers.get('X-Time');
      text('clock', fmt(frameTime, 3) + ' s');
      $('frame').value = $('timeline').value = n;
      $('timeline').setAttribute('aria-valuetext', 'Frame ' + n + ', ' + frameTime.toFixed(3) + ' s');
      $('prev').disabled = n === 0;
      $('next').disabled = n === last();
      draw();
      drawChart();
      if (!editing) numbers();
      if (playing && wanted === null) {
        if (n === last()) stop();
        else {
          await new Promise((r) => setTimeout(r, Math.max(1, 1000 / (video.fps || 25) - 15)));
          if (playing && wanted === null) wanted = n + 1;
        }
      }
    }
  } catch (e) {
    stop();
    error(e);
  } finally {
    fetching = false;
    if (wanted !== null) pump();
  }
}
function navigate(n) {
  stop();
  requestFrame(n);
}
$('timeline').oninput = (e) => navigate(+e.target.value);
$('frame').onchange = (e) => navigate(+e.target.value);
$('prev').onclick = () => navigate(current - 1);
$('next').onclick = () => navigate(current + 1);
$('play').onclick = () => {
  if (playing) {
    stop();
    return;
  }
  playing = true;
  icon($('play'), 'pause');
  requestFrame(current === last() ? 0 : current + 1);
};

function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    r = Math.min(2, devicePixelRatio);
  if (el.width !== Math.round(w * r) || el.height !== Math.round(h * r)) {
    el.width = Math.round(w * r);
    el.height = Math.round(h * r);
  }
  let g = el.getContext('2d');
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  return [g, w, h];
}
const base = () =>
  Math.min($('image').clientWidth / video.width, $('image').clientHeight / video.height);
const factor = () => base() * camera.z;
function rectPoints(p, q) {
  return [p, [q[0], p[1]], q, [p[0], q[1]]];
}
function makeShape(k, p, q) {
  let [x, y] = p,
    [u, v] = q;
  if (k === 'rect') return { shape: 'polygon', vertices: rectPoints(p, q) };
  if (k === 'circle') {
    let r = Math.min(Math.hypot(x - u, y - v), x, y, video.width - 1 - x, video.height - 1 - y);
    return { shape: k, ellipse: [x, y, r, r] };
  }
  return { shape: k, ellipse: [(x + u) / 2, (y + v) / 2, Math.abs(x - u) / 2, Math.abs(y - v) / 2] };
}
function handles(a) {
  if (a.shape === 'polygon') return a.vertices;
  let [x, y, r, s] = a.ellipse;
  return [
    [x + r, y],
    [x - r, y],
    [x, y + s],
    [x, y - s],
  ];
}
function draw() {
  if (!video) return;
  const [g, w, h] = canvas('image'),
    z = factor();
  const tx = w / 2 - camera.x * z,
    ty = h / 2 - camera.y * z;
  text('zoom', Math.round(camera.z * 100) + '%');
  text('frameTag', (active()?.id || 'Full frame') + ' · Frame ' + current);
  const sc = editing ? scale() : state.summary.scale;
  const target = (105 * sc) / z,
    unit = 10 ** Math.floor(Math.log10(target));
  let mm = unit * (target / unit >= 5 ? 5 : target / unit >= 2 ? 2 : 1);
  show('scaleBar', sc > 0 && Number.isFinite(mm));
  $('scaleBar').style.width = (mm / sc) * z + 'px';
  text('scaleBar', (state.config.demo ? '≈ ' : '') + Number(mm.toPrecision(3)) + ' mm');
  g.save();
  g.translate(tx, ty);
  g.scale(z, z);
  if (bitmap) g.drawImage(bitmap, 0, 0, video.width, video.height);
  function stroke(ps, color, closed = false, thickness = 2) {
    g.beginPath();
    for (const [x, y] of ps) g.lineTo(x, y);
    if (closed) g.closePath();
    g.lineWidth = thickness / z;
    g.strokeStyle = color;
    g.stroke();
  }
  function dot(x, y, r, c) {
    g.beginPath();
    g.arc(x, y, r / z, 0, 2 * Math.PI);
    g.fillStyle = c;
    g.fill();
    g.strokeStyle = '#403026';
    g.lineWidth = 1 / z;
    g.stroke();
  }
  function outline(a, color) {
    if (a.shape === 'polygon') stroke(a.vertices, color, true);
    else {
      g.beginPath();
      g.ellipse(...a.ellipse, 0, 0, Math.PI * 2);
      g.lineWidth = 2 / z;
      g.strokeStyle = color;
      g.stroke();
    }
  }
  if (editing || $('showROI').checked)
    areas.forEach((a, i) => {
      let c = sel === i ? '#885d57' : '#596779';
      outline(a, c);
      if (editing && i === sel) for (let xy of handles(a)) dot(...xy, 4.5, '#fff');
      const [l, t] = bounds(a);
      g.font = '600 ' + 12 / z + 'px system-ui';
      g.fillStyle = c;
      g.fillRect(l, t, g.measureText(a.id).width + 14 / z, 22 / z);
      g.fillStyle = 'white';
      g.fillText(a.id, l + 7 / z, t + 15 / z);
    });
  if (editing && draft.length) {
    if (draft.length === 2 && ['circle', 'ellipse', 'rect'].includes(tool))
      outline(makeShape(tool, ...draft), '#956b5e');
    else {
      stroke(draft, '#956b5e');
      for (let pt of draft) dot(...pt, 4, '#fff');
    }
  }
  if (!editing && layer) {
    tips.drawGhosts(g, stroke);
    if ($('showPath').checked) {
      let prev = null;
      for (let i = Math.max(0, current - 300); i <= current && i < rows.length; i++) {
        const r = rows[i],
          pt = r[4] == null ? null : [r[4] / sc, r[5] / sc];
        if (prev && pt) stroke([prev, pt], '#62758c', false, 1.6);
        prev = pt;
      }
    }
    if ($('showMask').checked && state.config.purpose !== 'position')
      for (let c of layer.contours) stroke(c, '#b67468', true, 2);
    tips.midline(g, stroke);
    if ($('showCenter').checked && layer.x != null) dot(layer.x, layer.y, 4.8, '#fff');
    tips.draw(g, z);
  }
  g.restore();
}
document.querySelectorAll('#viewTools input').forEach((el) => (el.onchange = draw));
function zoomBy(k, x = 0, y = 0) {
  let z = factor();
  camera.z = Math.max(1, Math.min(32, camera.z * k));
  camera.x += x * (1 / z - 1 / factor());
  camera.y += y * (1 / z - 1 / factor());
  if (camera.z === 1) resetCamera();
  clampCam();
  draw();
}
function clampCam() {
  camera.x = Math.max(0, Math.min(camera.x, video.width));
  camera.y = Math.max(0, Math.min(camera.y, video.height));
}
$('minus').onclick = () => zoomBy(0.8);
$('plus').onclick = () => zoomBy(1.25);
$('zoom').onclick = () => {
  resetCamera();
  draw();
};
$('focus').onclick = fitRegion;
$('image').onwheel = (e) => {
  e.preventDefault();
  zoomBy(
    Math.exp(-e.deltaY * 0.002),
    e.offsetX - $('image').clientWidth / 2,
    e.offsetY - $('image').clientHeight / 2,
  );
};

function numbers() {
  const r = rows[current];
  if (!r || !layer) return;
  const lines = [['Position X / Y', r[4] == null ? '—' : fmt(r[4], 2) + ' / ' + fmt(r[5], 2) + ' mm']];
  if (state.config.purpose !== 'position') {
    lines.push(
      ['Projected area', r[1] == null ? '—' : fmt(r[1]) + ' mm²'],
      ['Relative depth', fmt(r[2], 4)],
    );
  }
  if (state.config.purpose === 'shape') lines.push(['Chord / arc', fmt(tips.ratio(current, r[3]), 4)]);
  $('metrics').innerHTML = lines
    .map(([l, v]) => '<div class="stat"><span>' + l + '</span><b>' + v + '</b></div>')
    .join('');
  text('source', { tracker: 'Tracker', image: 'Image rescue', unknown: 'Missing' }[layer.source]);
  let messages = {
    multiple_components: 'Multiple disconnected regions',
    holes: 'The mask contains holes',
    no_skeleton: 'No usable skeleton',
    outside: 'Midline extends outside the mask',
    tracking_quality: 'Tracking failed quality control for this frame.',
    low_resolution: 'Position only at this resolution.',
    detection_failed: 'No animal detected.',
    invalid_tracking: 'No valid position.',
    no_mask: 'No usable mask.',
  };
  let why = layer.mask !== 'ok' ? layer.mask : layer.axis;
  text('reason', ['ok', 'not_requested'].includes(why) ? '' : messages[why] || 'No midline · ' + why);
}
function drawChart() {
  if (editing || !rows.length) return;
  const [g, w, h] = canvas('chart'),
    k = +$('metric').value;
  const a = rows.map((r, i) => (k === 3 ? tips.ratio(i, r[k]) : r[k])),
    end = rows.at(-1)[0] || 1;
  const css = getComputedStyle(document.documentElement),
    color = (name) => css.getPropertyValue('--' + name);
  let hi = -Infinity,
    lo = Infinity,
    peak = -1;
  a.forEach((v, i) => {
    if (v != null) {
      if (v > hi) {
        hi = v;
        peak = i;
      }
      lo = Math.min(v, lo);
    }
  });
  $('jump').disabled = peak < 0;
  $('jump').onclick = () => navigate(peak);
  text('value', a[current] == null ? 'Missing' : fmt(a[current], 4) + ' ' + fields[k][1]);
  text(
    'metricNote',
    fields[k][2] +
      (k === 3 && tips.hasEdits() ? ' · Includes tip edits and suggestions' : '') +
      ' · Time (s)',
  );
  if (peak < 0) {
    g.fillStyle = color('muted');
    g.textAlign = 'center';
    g.fillText('No valid readings for this arena.', w / 2, h / 2);
    return;
  }
  if (hi === lo) {
    hi += 0.01;
    lo -= 0.01;
  }
  const x = (t) => 57 + (t / end) * (w - 77),
    y = (v) => h - 26 - ((v - lo) / (hi - lo)) * (h - 46);
  g.font = '11px ui-monospace,monospace';
  g.fillStyle = color('muted');
  g.strokeStyle = color('line');
  g.lineWidth = 1;
  for (let f of [0, 0.5, 1]) {
    let v = lo + (hi - lo) * f;
    g.textAlign = 'right';
    g.fillText(fmt(v), 50, y(v) + 4);
    g.beginPath();
    g.moveTo(x(0), y(v));
    g.lineTo(x(end), y(v));
    g.stroke();
  }
  g.textAlign = 'center';
  for (let j = 0; j <= 4; j++) g.fillText(fmt((j * end) / 4, 1), x((j * end) / 4), h - 5);
  g.strokeStyle = color('chart');
  g.lineWidth = 1.9;
  g.beginPath();
  let gap = true;
  a.forEach((v, i) => {
    if (v == null) {
      gap = true;
      return;
    }
    g[gap ? 'moveTo' : 'lineTo'](x(rows[i][0]), y(v));
    gap = false;
  });
  g.stroke();
  if (!rows[current]) return;
  let at = x(rows[current][0]);
  g.strokeStyle = color('accent');
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(at, 10);
  g.lineTo(at, h - 25);
  g.stroke();
  if (a[current] != null) {
    g.beginPath();
    g.arc(at, y(a[current]), 4, 0, 2 * Math.PI);
    g.fillStyle = color('accent');
    g.fill();
  }
}
$('chart').onclick = (e) => {
  if (!rows.length) return;
  let time = ((e.offsetX - 57) / ($('chart').clientWidth - 77)) * rows.at(-1)[0];
  let j = 0;
  for (let i = 1; i < rows.length; i++)
    if (Math.abs(rows[i][0] - time) < Math.abs(rows[j][0] - time)) j = i;
  navigate(j);
};
$('metric').onchange = drawChart;
function setTool(k) {
  stop();
  tool = k;
  draft = [];
  drag = null;
  const tip = {
    select: 'Drag an arena to move it or a white handle to resize it.',
    circle: 'Drag from the center of the arena to its rim.',
    ellipse: 'Drag across opposite corners of the box enclosing the ellipse.',
    rect: 'Drag from one corner of the rectangle to the other.',
    poly: 'Click along the boundary. Press Enter or choose Close polygon to finish.',
    scale: 'Drag along a known distance and enter its length in millimeters.',
    body: 'Drag along the animal while its body is extended.',
  };
  text('instruction', tip[k]);
  document
    .querySelectorAll('[data-shape]')
    .forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.shape === k)));
  text(
    'explain',
    'Use one arena per animal and leave a gap between arenas. Press Esc to cancel. Hold Space and drag to pan.',
  );
  show('finish', k === 'poly');
  $('finish').disabled = true;
  document
    .querySelectorAll('[data-tool]')
    .forEach((b) => b.classList.toggle('active', b.dataset.tool === k));
  $('image').style.cursor = k === 'select' ? 'grab' : 'crosshair';
  draw();
}
function snapshot() {
  undo.push({ areas: structuredClone(areas), sel, scale: $('scale').value });
  if (undo.length > 50) undo.shift();
}
function warning() {
  const demo = state.config.demo,
    estimated = state.config.estimatedBackground === bg;
  text(
    'warn',
    (demo ? 'Example only. Scale and body length are approximate. ' : '') +
      (!bg
        ? 'Background estimated from the opening frames. Check for missed outlines when the animal stays still.'
        : estimated
          ? 'Background estimated from the first frame.'
          : 'Check that the background aligns with the recording.'),
  );
}
function refreshSettings() {
  warning();
  $('undo').disabled = !undo.length;
  $('regions').replaceChildren();
  show('fields', !!active());
  if (!areas.length) text('regions', 'Draw one arena per animal on the video.');
  areas.forEach((a, i) => {
    let div = document.createElement('div');
    div.className = 'item' + (sel === i ? ' selected' : '');
    let b = document.createElement('button'),
      s = document.createElement('span');
    s.textContent = a.id + ' ' + cn[a.shape];
    b.append(s);
    icon(b, a.shape === 'polygon' ? 'poly' : a.shape);
    b.onclick = () => {
      sel = i;
      setTool('select');
      refreshSettings();
    };
    let del = document.createElement('button');
    icon(del, 'x');
    del.title = 'Remove ' + a.id;
    del.setAttribute('aria-label', del.title);
    del.onclick = () => {
      snapshot();
      areas.splice(i, 1);
      sel = Math.max(0, Math.min(sel, areas.length - 1));
      setTool('select');
      refreshSettings();
    };
    div.append(b, del);
    $('regions').append(div);
  });
  $('idField').value = active()?.id || '';
  $('length').value = active()?.body_length_mm || '';
  $('lineBody').disabled = !active() || !scale();
  document.querySelector('[data-tool=body]').disabled = $('lineBody').disabled;
  let px = active()?.body_length_mm / scale();
  text(
    'mode',
    Number.isFinite(px) && px > 0
      ? px.toFixed(1) + ' px · ' + (px < 192 ? 'Position only' : 'Outline enabled')
      : 'Set scale and length',
  );
  text('background', bg ? bg.split(/[\\/]/).pop() : 'Choose background (.npy)');
  icon($('background'), 'photo');
  show('clearBG', !!bg);
  text(
    'bgNote',
    bg
      ? state.config.demo && bg === state.config.estimatedBackground
        ? 'Estimated for this example.'
        : 'Check alignment with the current video.'
      : 'Leave blank to use the opening frames.',
  );
  const purpose = $('purpose').value;
  text(
    'scope',
    {
      shape: 'Includes area, indentation depth and a frame-by-frame midline.',
      outline: 'Includes area and indentation depth. Skips midline extraction.',
      position: 'Summarizes positions. The tracker still saves any valid masks.',
    }[purpose],
  );
  const ids = areas.map((a) => a.id.toLowerCase());
  let msg = !(scale() > 0)
    ? 'Set the scale to continue.'
    : !areas.length
      ? 'Add an arena to continue.'
      : areas.some((a) => !(a.body_length_mm > 0))
        ? 'Enter or measure body length for ' + areas.find((a) => !(a.body_length_mm > 0)).id + '.'
        : ids.some((x) => !/^[a-z0-9_-]+$/.test(x)) || new Set(ids).size < ids.length
          ? 'Give each arena a unique ID.'
          : '';
  $('run').disabled = $('preview').disabled = !!msg;
  text(
    'check',
    msg ||
      (areas.some((a) => a.body_length_mm / scale() < 192)
        ? 'Below 192 px, Nutus reports positions only.'
        : 'Preview uses up to 60 frames in portable mode.'),
  );
  draw();
}
function addShape(a) {
  let [x, y, r, s] = bounds(a);
  if (r - x < 2 || s - y < 2) {
    toast('Draw a larger arena.');
    return;
  }
  snapshot();
  let i = 1,
    name;
  do {
    name = 'A' + String(i++).padStart(2, '0');
  } while (areas.some((a) => a.id.toLowerCase() === name.toLowerCase()));
  areas.push({
    ...a,
    id: name,
    body_length_mm: null,
    body_length_confirmed: true,
    body_length_method: 'entered',
  });
  sel = areas.length - 1;
  setTool('select');
  refreshSettings();
  $('regions').scrollTop = $('regions').scrollHeight;
  $('length').focus();
}
function point(e) {
  let r = $('image').getBoundingClientRect();
  return [
    Math.min(video.width - 1, Math.max(0, camera.x + (e.clientX - r.left - r.width / 2) / factor())),
    Math.min(video.height - 1, Math.max(0, camera.y + (e.clientY - r.top - r.height / 2) / factor())),
  ];
}
function hit(a, [x, y]) {
  if (a.shape !== 'polygon') {
    let [u, v, r, s] = a.ellipse;
    return ((x - u) / r) ** 2 + ((y - v) / s) ** 2 <= 1;
  }
  let ok = false,
    p = a.vertices;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
    let [a, b] = p[i],
      [c, d] = p[j];
    if (b > y !== d > y && x < ((c - a) * (y - b)) / (d - b) + a) ok = !ok;
  }
  return ok;
}
let space = false;
$('image').onpointerdown = (e) => {
  if (e.button !== 0 || !bitmap) return;
  stop();
  document.activeElement?.blur();
  const pt = point(e);
  $('image').setPointerCapture(e.pointerId);
  if (!space && tips.down(pt)) return;
  if (!space && editing && tool === 'poly') {
    draft.push(pt);
    $('finish').disabled = draft.length < 3;
    draw();
    return;
  }
  if (!space && editing && tool !== 'select') {
    draft = [pt, pt];
    drag = { kind: 'draw' };
    return;
  }
  if (editing && !space) {
    let h = active()
      ? handles(active()).findIndex((p) => Math.hypot(pt[0] - p[0], pt[1] - p[1]) * factor() < 10)
      : -1;
    let i = h >= 0 ? sel : areas.findIndex((a) => hit(a, pt));
    if (i >= 0) {
      sel = i;
      snapshot();
      refreshSettings();
      drag = { kind: 'move', pt, h, old: structuredClone(active()) };
      return;
    }
  }
  drag = { kind: 'pan', x: e.clientX, y: e.clientY, origin: { ...camera } };
};
$('image').onpointermove = (e) => {
  if (tips.move(e)) return;
  if (!drag) return;
  const p = point(e);
  if (drag.kind === 'pan') {
    endFollow();
    camera.x = drag.origin.x - (e.clientX - drag.x) / factor();
    camera.y = drag.origin.y - (e.clientY - drag.y) / factor();
    clampCam();
  } else if (drag.kind === 'draw') draft[1] = p;
  else {
    let { old, h, pt } = drag,
      a = active();
    if (h < 0) {
      let [x, y, r, s] = bounds(old),
        dx = Math.max(-x, Math.min(video.width - 1 - r, p[0] - pt[0])),
        dy = Math.max(-y, Math.min(video.height - 1 - s, p[1] - pt[1]));
      if (a.shape === 'polygon') a.vertices = old.vertices.map(([u, v]) => [u + dx, v + dy]);
      else {
        a.ellipse[0] = old.ellipse[0] + dx;
        a.ellipse[1] = old.ellipse[1] + dy;
      }
    } else if (a.shape === 'polygon') a.vertices[h] = p;
    else {
      let [x, y] = old.ellipse,
        mx = Math.min(x, video.width - 1 - x),
        my = Math.min(y, video.height - 1 - y);
      let r = Math.max(1, h < 2 ? Math.abs(p[0] - x) : Math.abs(p[1] - y));
      if (a.shape === 'circle') a.ellipse = [x, y, Math.min(r, mx, my), Math.min(r, mx, my)];
      else a.ellipse[h < 2 ? 2 : 3] = Math.min(r, h < 2 ? mx : my);
    }
  }
  draw();
};
$('image').onpointerup = (e) => {
  if (tips.up(e)) return;
  if (!drag) return;
  let kind = drag.kind;
  drag = null;
  if (kind !== 'draw') return;
  let [p, q] = [draft[0], point(e)];
  draft = [p, q];
  draw();
  const distance = Math.hypot(p[0] - q[0], p[1] - q[1]);
  if (distance < 2) {
    draft = [];
    draw();
    toast('Draw a line at least two pixels long.');
    return;
  }
  if (tool === 'body') {
    snapshot();
    active().body_length_mm = +(distance * scale()).toFixed(5);
    active().body_length_method = 'drawn';
    setTool('select');
    refreshSettings();
  } else if (tool === 'scale') {
    dialog(
      'Calibrate',
      '<p>Line length ' +
        distance.toFixed(2) +
        ' px. Enter the actual distance in millimeters.</p><input id="mm" type="number" min="0" step="any" aria-label="Known distance in millimeters"><div class="line"><button class="primary" id="apply">Set scale</button></div>',
    );
    $('mm').focus();
    $('apply').onclick = () => {
      if (!(+$('mm').value > 0)) return;
      snapshot();
      updateScale(+$('mm').value / distance);
      $('modal').close();
    };
    $('mm').onkeydown = (e) => {
      if (e.key === 'Enter') $('apply').click();
    };
    $('modal').addEventListener('close', () => setTool('select'), { once: true });
  } else addShape(makeShape(tool, p, q));
};
$('image').onpointercancel = () => {
  tips.interruptDrag();
  drag = null;
  draft = [];
  draw();
};
$('finish').onclick = () => {
  if (draft.length >= 3) addShape({ shape: 'polygon', vertices: draft });
};
$('undo').onclick = () => {
  if (!undo.length) return;
  let old = undo.pop();
  areas = old.areas;
  sel = old.sel;
  $('scale').value = old.scale;
  setTool('select');
  refreshSettings();
};
document.querySelectorAll('[data-shape]').forEach((b) => (b.onclick = () => setTool(b.dataset.shape)));
document.querySelectorAll('[data-tool]').forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
$('lineScale').onclick = () => setTool('scale');
$('lineBody').onclick = () => setTool('body');
$('add').onclick = () => {
  setTool('circle');
  toast('Drag to draw a circle or select another shape.');
};
function updateScale(value) {
  areas.forEach((a) => {
    if (a.body_length_method === 'drawn') {
      a.body_length_mm = null;
      a.body_length_method = 'entered';
    }
  });
  $('scale').value = value;
  refreshSettings();
}
$('scale').onchange = (e) => updateScale(e.target.value);
$('length').onchange = (e) => {
  if (active()) {
    snapshot();
    active().body_length_mm = +e.target.value;
    active().body_length_method = 'entered';
    refreshSettings();
  }
};
$('idField').onchange = (e) => {
  if (active()) {
    snapshot();
    active().id = e.target.value.trim();
    refreshSettings();
  }
};
$('purpose').onchange = refreshSettings;
$('saveConfig').onclick = () =>
  saveFile(
    new Blob([
      JSON.stringify(
        { width: video.width, height: video.height, scale_mm_per_px: scale(), arenas: areas },
        null,
        2,
      ),
    ]),
    'studio-settings.json',
  );
$('loadConfig').onclick = () => $('configFile').click();
$('configFile').onchange = async (e) => {
  let f = e.target.files[0];
  if (!f) return;
  e.target.value = '';
  let o = JSON.parse(await f.text());
  if (
    o.width !== video.width ||
    o.height !== video.height ||
    !Array.isArray(o.arenas) ||
    !o.arenas.every(
      (a) =>
        typeof a.id === 'string' &&
        (a.shape === 'polygon'
          ? Array.isArray(a.vertices) &&
            a.vertices.length >= 3 &&
            a.vertices.every((q) => q.length === 2 && q.every(Number.isFinite))
          : ['circle', 'ellipse'].includes(a.shape) &&
            a.ellipse?.length === 4 &&
            a.ellipse.every(Number.isFinite) &&
            Math.min(...a.ellipse.slice(2)) > 0),
    )
  )
    throw Error('Check the arena format and video dimensions.');
  snapshot();
  areas = o.arenas.map((a) => ({
    ...a,
    body_length_confirmed: true,
    body_length_method: a.body_length_method || 'entered',
  }));
  sel = 0;
  $('scale').value = o.scale_mm_per_px;
  setTool('select');
  refreshSettings();
  toast('Check the scale and each arena before you run.');
};

async function start(preview) {
  stop();
  show('error', false);
  $('progress').showModal();
  text('stage', 'Preparing analysis');
  text('stageNote', 'Checking the source video.');
  $('progress').querySelector('progress').removeAttribute('value');
  try {
    const payload = editing
      ? { arenas: areas, scale: scale(), purpose: $('purpose').value, background: bg }
      : state.config;
    await api('start', { ...payload, preview });
    watch();
  } catch (e) {
    $('progress').close();
    state.summary = null;
    show('back', false);
    if (!editing) await mode(true);
    error(e);
  }
}
let watching = 0;
async function watch() {
  const id = ++watching;
  if (!$('progress').open) $('progress').showModal();
  try {
    const s = await api('status');
    if (id !== watching) return;
    if (!s.busy) {
      $('progress').close();
      await loadState(s);
      toast('Results saved on this computer.');
      return;
    }
    text('stage', s.stage);
    text(
      'stageNote',
      s.n
        ? 'Processing frame ' + s.n + '. Keep Studio open.'
        : 'Keep Studio open while the analysis runs.',
    );
    timer = setTimeout(watch, 700);
  } catch (e) {
    $('progress').close();
    state.summary = null;
    show('back', false);
    if (!editing) await mode(true);
    error(e);
  }
}
$('progress').oncancel = (e) => e.preventDefault();
$('stop').onclick = async () => {
  watching++;
  clearTimeout(timer);
  let reset = await api('cancel');
  $('progress').close();
  await loadState(reset);
  toast('Stopped. Incomplete runs are hidden from the run list.');
};
$('preview').onclick = () => start(true);
$('run').onclick = $('full').onclick = () => start(false);
document.querySelectorAll('[data-file]').forEach(
  (b) =>
    (b.onclick = async () => {
      const file = b.dataset.file,
        r = await api('download', { file }, true);
      saveFile(await r.blob(), file);
    }),
);
window.onkeydown = (e) => {
  if (tips.key(e)) return;
  if (
    !video ||
    document.querySelector('dialog[open]') ||
    /INPUT|SELECT/.test(e.target.tagName) ||
    (e.target.tagName === 'BUTTON' && e.code === 'Space')
  )
    return;
  if (!editing && !e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'f' && !e.repeat)
    $('followBody').click();
  if (e.key === 'Escape' && editing) setTool('select');
  if (e.key === 'Enter' && editing && tool === 'poly') $('finish').click();
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    navigate(current + (e.key === 'ArrowRight' ? 1 : -1));
  }
  if (e.code === 'Space') {
    e.preventDefault();
    if (!e.repeat) space = true;
  }
};
window.onkeyup = (e) => {
  if (e.code === 'Space' && space) {
    space = false;
    if (!moved) $('play').click();
    moved = false;
  }
};
let moved = false;
$('image').addEventListener('pointermove', () => {
  if (space && drag) moved = true;
});
window.onblur = () => {
  space = false;
  moved = false;
  stop();
};
new ResizeObserver(() => {
  draw();
  drawChart();
}).observe($('viewport'));
const tips = createTipEditor();
theme(localStorage.nutusTheme === 'dark');
api('state').then(loadState).catch(error);
