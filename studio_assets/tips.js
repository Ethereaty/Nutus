'use strict';

// Same 49-segment allocation and shape-preserving cubic as _interpolate in
// midline_guides.py. The server still validates the path against the actual mask.
function guideCurve(points) {
  if (points.length < 3 || points.length > 50) return points;
  const h = points.slice(1).map(([x, y], i) => Math.hypot(x - points[i][0], y - points[i][1]));
  if (h.some((d) => d < 0.5)) return points;
  const count = h.map(() => 1);
  for (let extra = 50 - points.length; extra > 0; extra--) {
    let best = 0;
    for (let i = 1; i < h.length; i++) if (h[i] / count[i] > h[best] / count[best]) best = i;
    count[best]++;
  }
  function edge(a, b, m, n) {
    const v = ((2 * a + b) * m - a * n) / (a + b);
    if (v * m <= 0) return 0;
    return m * n <= 0 && Math.abs(v) > 3 * Math.abs(m) ? 3 * m : v;
  }
  const slopes = [0, 1].map((k) => {
    const m = h.map((v, i) => (points[i + 1][k] - points[i][k]) / v);
    return points.map((_, i) => {
      if (i === 0) return edge(h[0], h[1], m[0], m[1]);
      if (i === h.length) return edge(h.at(-1), h.at(-2), m.at(-1), m.at(-2));
      if (m[i - 1] * m[i] <= 0) return 0;
      const a = 2 * h[i] + h[i - 1],
        b = h[i] + 2 * h[i - 1];
      return (a + b) / (a / m[i - 1] + b / m[i]);
    });
  });
  const curve = [];
  count.forEach((n, i) => {
    for (let j = 0; j < n; j++) {
      if (j === 0) {
        curve.push(points[i]);
        continue;
      }
      const t = j / n,
        u = 1 - t;
      curve.push(
        points[i].map(
          (v, k) =>
            u * u * (1 + 2 * t) * v +
            t * t * (1 + 2 * u) * points[i + 1][k] +
            h[i] * t * u * (u * slopes[k][i] - t * slopes[k][i + 1]),
        ),
      );
    }
  });
  return [...curve, points.at(-1)];
}

function reviewIndex(rows) {
  const issues = [],
    gaps = [];
  let suggested = 0,
    unmarked = 0,
    edited = false;
  rows.forEach((r, i) => {
    if (r.points) edited = true;
    if (r.status === 'suggested') suggested++;
    if (r.status === 'unmarked') {
      unmarked++;
      if (rows[i - 1]?.status !== 'unmarked') gaps.push(i);
    }
    if (['review', 'conflict', 'missing'].includes(r.status) || (r.points && !r.axis)) issues.push(i);
  });
  return { issues, issueSet: new Set(issues), gaps, suggested, unmarked, edited };
}

// This editor only changes the per-arena sidecar. All points use source image indices.
function createTipEditor() {
  let previousMetric = null,
    index = null;
  let session = 0,
    data = null,
    writing = false,
    placing = null,
    moving = null,
    past = [],
    future = [];
  let draftLine = null,
    dragNode = null;
  const lockIds = [
    'toggleTips',
    'region',
    'edit',
    'tipDir',
    'tipRadius',
    'tipUndo',
    'tipRedo',
    'ghostTips',
    'nextIssue',
    'checkDirection',
    'nextGap',
    'keyPrev',
    'keyNext',
    'play',
    'timeline',
    'frame',
    'next',
    'prev',
    'demo',
    'open',
    'history',
    'jump',
    'metric',
  ];
  let held = null;
  function lock(on) {
    if (on) {
      if (!held) held = Object.fromEntries(lockIds.map((k) => [k, $(k).disabled]));
      lockIds.forEach((k) => ($(k).disabled = true));
    } else if (held) {
      lockIds.forEach((k) => ($(k).disabled = held[k]));
      held = null;
    }
  }
  function distanceToSegment(p, a, b) {
    const dx = b[0] - a[0],
      dy = b[1] - a[1];
    const t = Math.min(
      1,
      Math.max(0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)),
    );
    return Math.hypot(p[0] - a[0] - dx * t, p[1] - a[1] - dy * t);
  }
  function simplify(pts, tolerance) {
    // Keep the bends in a freehand stroke, then store a small editable polygon.
    const idx = [0, pts.length - 1];
    while (idx.length < 30) {
      let chosen = -1,
        err = tolerance,
        slot;
      for (let i = 1; i < idx.length; i++) {
        for (let j = idx[i - 1] + 1; j < idx[i]; j++) {
          const d = distanceToSegment(pts[j], pts[idx[i - 1]], pts[idx[i]]);
          if (d > err) {
            err = d;
            chosen = j;
            slot = i;
          }
        }
      }
      if (chosen < 0) break;
      idx.splice(slot, 0, chosen);
    }
    return idx.map((i) => pts[i]);
  }
  // Confirmed guided suggestions contain every interior sample. Treat these
  // as a sampled path, not 48 overlapping handles, until the user edits it.
  function handlesForFrame() {
    const controls = data.state.guides[current];
    return controls?.length === 48 ? null : controls;
  }
  function draft(fixed) {
    if (!available()) return;
    stop();
    cancel();
    const r = $row();
    const manual = handlesForFrame();
    let pts = [];
    if (fixed) {
      if (manual) pts = [r.points[0], ...manual, r.points[1]];
      else if (r.axis) {
        // Use source-pixel tolerance so that zooming never changes a keyframe.
        pts = simplify(r.axis, Math.max(0.7, r.arc_px * 0.004));
        if (pts.length === 2) pts.splice(1, 0, r.axis[Math.floor(r.axis.length / 2)]);
      } else pts = r.points;
    }
    draftLine = { fixed, pts: structuredClone(pts), selected: -1, history: [], redo: [] };
    $('image').style.cursor = 'crosshair';
    $('showAxis').checked = true;
    draw();
  }
  function snapshotLine() {
    const { fixed, pts, selected } = draftLine;
    return { fixed, pts: structuredClone(pts), selected };
  }
  function recordLine(before) {
    draftLine.history.push(before);
    draftLine.redo = [];
  }
  function restoreLine(from, to) {
    if (!draftLine || !draftLine[from].length || dragNode) return;
    draftLine[to].push(snapshotLine());
    Object.assign(draftLine, draftLine[from].pop());
    draw();
  }
  function beginPoint(p) {
    const d = draftLine,
      points = d.pts;
    const before = snapshotLine();
    const near = points.map((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) * factor());
    const idx = near.indexOf(Math.min(...near));
    if (idx !== -1 && near[idx] <= 10) {
      d.selected = idx;
      dragNode = { index: idx, before, delta: points[idx].map((v, j) => v - p[j]) };
      draw();
      return;
    }
    if (points.length >= 50) {
      toast('A guide can contain up to 50 points.');

      return;
    }
    if (d.fixed) {
      const distance = points.slice(1).map((v, i) => distanceToSegment(p, points[i], v));
      let slot = distance.indexOf(Math.min(...distance)) + 1;
      points.splice(slot, 0, p);
      dragNode = { index: slot };
    } else {
      points.push(p);
      dragNode = points.length === 1 ? { ink: true } : { index: points.length - 1 };
    }
    d.selected = points.length === 1 ? 0 : dragNode.index;
    dragNode.before = before;
    draw();
  }
  function handle(g, z, x, y, selected = false) {
    if (selected) {
      g.beginPath();
      g.arc(x, y, 8 / z, 0, Math.PI * 2);
      g.lineWidth = 2 / z;
      g.strokeStyle = '#fff';
      g.stroke();
    }
    g.beginPath();
    g.arc(x, y, 4.6 / z, 0, Math.PI * 2);
    g.fillStyle = '#fff7de';
    g.fill();
    g.lineWidth = 1.6 / z;
    g.strokeStyle = '#774e3f';
    g.stroke();
  }
  function paintDraft(g, z) {
    const p = draftLine.pts;
    if (!p.length) return;
    g.save();
    g.beginPath();
    for (const [x, y] of dragNode?.ink ? p : guideCurve(p)) g.lineTo(x, y);
    g.lineWidth = 2 / z;
    g.strokeStyle = '#ffe3ab';
    g.stroke();
    g.textAlign = 'center';
    g.font = 'bold ' + 12 / z + 'px system-ui';
    p.forEach(([x, y], i) => {
      const end = i === 0 || ((p.length >= 3 || draftLine.fixed) && i === p.length - 1);
      if (end) {
        g.fillStyle = colors[i ? 1 : 0];
        g.fillRect(x - 10 / z, y - 32 / z, 20 / z, 20 / z);
        g.fillStyle = 'white';
        g.fillText(i ? 'T' : 'H', x, y - 18 / z);
      }
      if (!dragNode?.ink || end) handle(g, z, x, y, i === draftLine.selected);
    });
    g.restore();
  }
  $('midPoints').onclick = () => draft(true);
  $('traceAxis').onclick = () => draft(false);
  $('discardLine').onclick = () => {
    cancel();
    draw();
    show('error', false);
  };
  $('undoNode').onclick = () => restoreLine('history', 'redo');
  $('redoNode').onclick = () => restoreLine('redo', 'history');
  $('deleteNode').onclick = () => {
    const d = draftLine;
    if (!d || dragNode || d.selected <= 0 || d.selected >= d.pts.length - 1) return;
    recordLine(snapshotLine());
    d.pts.splice(d.selected, 1);
    d.selected = -1;
    draw();
  };
  $('clearGuide').onclick = () => {
    const next = changes();
    delete next.guides[current];
    return write(next);
  };
  $('applyLine').onclick = async () => {
    const d = draftLine,
      id = session,
      n = current;
    if (!d || d.pts.length < 3 || dragNode) return;
    const next = changes();
    next.keys[n] = [d.pts[0], d.pts.at(-1)];
    next.guides[n] = d.pts.slice(1, -1);
    try {
      await write(next);
    } catch (e) {
      if (id === session && n === current) {
        draftLine = d;
        $('image').style.cursor = 'crosshair';
        draw();
      }
      error(e);
    }
  };
  const $row = () => data?.rows[current];
  const ends = () => (layer?.line ? [layer.line[0], layer.line.at(-1)] : null);
  const status = {
    manual: 'Keyframe',
    suggested: 'Suggested',
    unmarked: 'Unmarked',
    missing: 'No midline',
    blocked: 'Unclear',
    review: 'Check frame',
    conflict: 'Conflict',
  };
  const changes = () =>
    structuredClone({
      keys: data.state.keys,
      guides: data.state.guides || {},
      radius: data.state.radius,
      direction: data.state.direction,
    });
  const colors = ['#965449', '#465d78'];
  let labelPoints = [],
    applied = null;
  const correctedRow = (i) => (data || applied)?.rows[i];
  function restoreDisplay() {
    const r = correctedRow(current);
    const edited = Boolean(r?.points);
    show('tipCompareWrap', edited && !!layer?.line);
    show('fitInfo', edited && !draftLine);
    if (edited) {
      const why = {
        outside_mask: 'A tip is outside the mask. Adjust it to refit.',
        no_route: 'No reliable center path. Trace the midline inside the outline.',
        ambiguous_sides: 'Could not pair the two sides. Try a manual trace.',
        shape_conflict: 'The guide and the current outline disagree.',
        no_mask: 'No usable mask.',
        no_midline: 'No original midline to refit.',
      };
      text(
        'fitInfo',
        r.axis
          ? ({
              manual_curve: 'Hand-drawn',
              guided_sections: 'Guided',
              section_midpoints: r.status === 'manual' ? 'Centered' : 'Suggested',
            }[r.axis_status] || 'Edited') +
              ' midline · ' +
              fmt(r.arc_px * state.summary.scale, 3) +
              ' mm · Chord / arc ' +
              fmt(r.ratio, 4)
          : why[r.axis_status] || 'No valid fit.',
      );
    }
  }
  async function restore() {
    const id = session;
    const result = await api('tips', { arena: active().id, saved_only: true });
    if (id !== session || !result?.rows) return;
    applied = result;
    index = reviewIndex(result.rows);
    draw();
    numbers();
    drawChart();
  }
  function ratio(i, original) {
    const row = correctedRow(i);
    return row?.points ? (row.ratio ?? null) : original;
  }
  function midline(g, stroke) {
    const row = correctedRow(current);
    restoreDisplay();
    if (!$('showAxis').checked) return;
    if (row?.sections && $('showSections').checked && !draftLine) {
      g.save();
      for (const [a, b] of row.sections) {
        stroke([a, b], 'rgba(250,246,237,0.76)', false, 1.2);
        g.beginPath();
        g.arc((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 2.2 / factor(), 0, 2 * Math.PI);
        g.fillStyle = '#f1bd86';
        g.fill();
      }
      g.restore();
    }
    if (!row?.points && !moving && !draftLine) {
      if (layer.line) stroke(layer.line, '#e7cb95', false, 2.3);
      return;
    }
    if ($('compareRaw').checked && layer.line) {
      g.save();
      g.setLineDash([5 / factor(), 5 / factor()]);
      stroke(layer.line, '#f8f7f0', false, 1.5);
      g.restore();
    }
    if (draftLine) return;
    if (moving) {
      const controls = data.state.guides[current];
      if (controls) {
        stroke(guideCurve([moving.points[0], ...controls, moving.points[1]]), '#e7cb95', false, 2.5);
        return;
      }
      // Live preview only. The saved path is recomputed inside the mask.
      if (!row.axis && !layer.line) return;
      const line =
        row.axis || (moving.reverse || row.head_index === 49 ? [...layer.line].reverse() : layer.line);
      const preview = line.map((pt, i) =>
        pt.map((v, j) => {
          let t = moving.i ? 49 - i : i;
          let q = Math.max(0, 1 - t / 19);
          return v + q * q * (3 - 2 * q) * (moving.points[moving.i][j] - line[moving.i ? 49 : 0][j]);
        }),
      );
      stroke(preview, '#e7cb95', false, 2.5);
    } else if (row?.axis) stroke(row.axis, '#e7cb95', false, 2.5);
  }
  const available = () => data && !writing && !editing && layer && data.state.arena === active()?.id;
  const ghosts = () => !!data && $('ghostTips').checked;
  const keys = () =>
    Object.keys(data.state.keys)
      .map(Number)
      .sort((a, b) => a - b);
  function close(keep = false) {
    comparison = null;
    applied = keep ? data : null;
    if (!keep) index = null;
    if (previousMetric !== null) $('metric').value = previousMetric;
    previousMetric = null;
    $('results').classList.remove('editingTips');
    $('layout').classList.remove('reviewing');
    show('tipCompareWrap', false);
    show('fitInfo', false);
    session++;
    data = placing = moving = draftLine = dragNode = null;
    lock(false);
    if (!keep) {
      past = [];
      future = [];
    }
    writing = false;
    resetNeighbors();
    $('layout').classList.remove('withNeighbors');
    show('compareFramesLabel', false);
    show('tipTrack', false);
    show('tipPanel', false);
    show('normalResults', true);
    text('toggleTips', 'Edit midline & tips');
    text('tipSaved', '');
    $('toggleTips').disabled = false;
    $('image').style.cursor = 'grab';
  }
  async function toggle() {
    stop();
    if (data) {
      close(true);
      draw();
      numbers();
      drawChart();
      return;
    }
    if (!active() || !layer || !rows.length) return;
    const id = ++session;
    $('toggleTips').disabled = true;
    try {
      const response = await api('tips', { arena: active().id });
      if (id !== session) return;
      if (response.state.revision !== applied?.state.revision) {
        past = [];
        future = [];
      }
      data = response;
      comparison = null;
      index = reviewIndex(data.rows);
      applied = data;
      previousMetric = $('metric').value;
      if (state.config.purpose === 'shape') $('metric').value = '3';
      $('results').classList.add('editingTips');
      $('layout').classList.add('reviewing');
      drawChart();
      show('compareFramesLabel', true);
      show('tipTrack', true);
      show('tipPanel', true);
      show('normalResults', false);
      text('toggleTips', 'Done');
      $('tipDir').value = data.state.direction;
      $('tipRadius').value = data.state.radius;
      $('showAxis').checked = true;
      if (ghosts()) requestFrame(current);
      draw();
    } finally {
      if (id === session) $('toggleTips').disabled = false;
    }
  }
  async function write(next, op = 'edit') {
    if (!available()) return;
    stop();
    cancel();
    const id = session,
      old = changes();
    if (JSON.stringify(old) === JSON.stringify(next)) {
      draw();
      return;
    }
    writing = true;
    draw();
    try {
      const response = await api('tips', {
        arena: data.state.arena,
        change: next,
        revision: data.state.revision,
      });
      if (id !== session) return;
      data = response;
      comparison = null;
      index = reviewIndex(data.rows);
      if (op === 'undo') {
        past.pop();
        future.push(old);
      } else if (op === 'redo') {
        future.pop();
        past.push(old);
      } else {
        past.push(old);
        future = [];
      }
      if (past.length > 60) past.shift();
      show('error', false);
    } finally {
      if (id === session) {
        writing = false;
        lock(false);
        $('tipDir').value = data.state.direction;
        $('tipRadius').value = data.state.radius;
        $('showAxis').checked = true;
        draw();
        numbers();
        drawChart();
      }
    }
  }
  function pin(pair) {
    if (!available()) return;
    const next = changes();
    if (!pair || placing) delete next.guides[current];
    if (pair && $row()?.axis_status === 'guided_sections' && !placing && $row()?.axis) {
      next.guides[current] = $row().axis.filter((p, i) => i > 0 && i < 49 && i % 5 === 0);
    }
    if (pair === undefined) delete next.keys[current];
    else next.keys[current] = pair;
    return write(next);
  }
  function cancel() {
    placing = moving = draftLine = dragNode = null;
    lock(false);
    if (data) $('image').style.cursor = 'grab';
  }
  function place() {
    stop();
    if (placing) cancel();
    else {
      placing = { frame: current, head: null };
      $('image').style.cursor = 'crosshair';
    }
    draw();
  }
  function down(pt) {
    if (!data) return false;
    if (!available() || fetching || wanted !== null) return true;
    if (draftLine) {
      beginPoint(pt);
      return true;
    }
    if (placing) {
      if (placing.head) pin([placing.head, pt]);
      else {
        placing.head = pt;
        draw();
      }
      return true;
    }
    const r = $row(),
      points = r?.points || ends();
    if (!points || r.status === 'blocked') return false;
    const distance = (q) => Math.hypot(pt[0] - q[0], pt[1] - q[1]) * factor();
    let dist = points.map((q, i) =>
      Math.min(distance(q), labelPoints[i] ? distance(labelPoints[i]) : Infinity),
    );
    const i = dist[0] <= dist[1] ? 0 : 1;
    const controls = handlesForFrame() || [];
    const near = controls.map(distance);
    const nearest = near.indexOf(Math.min(...near));
    if (nearest >= 0 && near[nearest] < 10 && near[nearest] < dist[i]) {
      draft(true);
      beginPoint(pt);
      return true;
    }
    if (dist[i] > 14) {
      if (
        r.axis &&
        $('showAxis').checked &&
        layer.mask === 'ok' &&
        r.axis.some((p, k) => k > 0 && distanceToSegment(pt, r.axis[k - 1], p) * factor() <= 8)
      ) {
        draft(true);
        beginPoint(pt);
        return true;
      }
      return false;
    }
    // On a raw A/B line the selected end becomes H. Let the same gesture
    // place it precisely before committing the pair.
    const first = !r.points;
    moving = {
      i: first ? 0 : i,
      first,
      reverse: first && i === 1,
      frame: current,
      points: structuredClone(first && i === 1 ? [points[1], points[0]] : points),
      changed: false,
      delta: points[i].map((v, j) => v - pt[j]),
    };
    $('image').style.cursor = 'grabbing';
    return true;
  }
  function movedPosition(e, m) {
    return point(e).map((v, j) =>
      Math.min((j ? video.height : video.width) - 1, Math.max(0, v + m.delta[j])),
    );
  }
  function move(e) {
    if (draftLine && dragNode) {
      const pt = point(e);
      const pts = draftLine.pts;
      if (dragNode.ink) {
        if (Math.hypot(...pt.map((v, j) => v - pts.at(-1)[j])) * factor() > 4) pts.push(pt);
      } else pts[dragNode.index] = dragNode.delta ? movedPosition(e, dragNode) : pt;
      draw();
      return true;
    }
    if (!moving) return false;
    moving.points[moving.i] = movedPosition(e, moving);
    moving.changed = true;
    draw();
    return true;
  }
  function up(e) {
    if (draftLine && dragNode) {
      const pts = draftLine.pts;
      if (dragNode.ink && pts.length > 2) {
        pts[pts.length - 1] = point(e);
        draftLine.pts = simplify(pts, Math.max(1, 3 / factor()));
        if (draftLine.pts.length === 2) draftLine.pts.splice(1, 0, pts[Math.floor(pts.length / 2)]);
        draftLine.fixed = true;
        draftLine.selected = -1;
      }
      if (JSON.stringify(dragNode.before.pts) !== JSON.stringify(draftLine.pts))
        recordLine(dragNode.before);
      dragNode = null;
      draw();
      return true;
    }
    if (!moving) return false;
    const m = moving;
    cancel();
    if (m.frame === current && (m.first || m.changed)) {
      if (m.changed) m.points[m.i] = movedPosition(e, m);
      pin(m.points);
    } else draw();
    return true;
  }
  function interruptDrag() {
    if (dragNode && draftLine) Object.assign(draftLine, dragNode.before);
    dragNode = moving = null;
    if (!draftLine && !placing) $('image').style.cursor = 'grab';
  }
  function drawGhosts(g, stroke) {
    if (!ghosts() || !layer.ghosts) return;
    g.save();
    g.globalAlpha = 0.72;
    g.setLineDash([5 / factor(), 4 / factor()]);
    layer.ghosts.forEach((cs, i) => cs.forEach((c) => stroke(c, i ? '#a17a39' : '#536989', true, 1.7)));
    g.restore();
  }
  // Short delay keeps scrubbing responsive. Never show a crop for another
  // frame, arena or revision, even if a previous decode finishes late.
  let neighborTimer,
    neighborRequest = null;
  const panels = ['neighborPrev', 'neighborNext'];
  function resetNeighbors() {
    clearTimeout(neighborTimer);
    neighborRequest = null;
    for (const id of panels) $(id).dataset.ready = 'false';
  }
  function paintNeighbor(id, img, ov, row) {
    const [g, w, h] = canvas(id + 'Image');
    const pts = ov.contours.flat();
    if (!pts.length) pts.push(...(row.axis || ov.line || row.points || []));
    if (!pts.length) {
      if (ov.x == null) return false;
      pts.push([ov.x, ov.y]);
    }
    const [l, t, r, b] = bounds({ shape: 'polygon', vertices: pts });
    const span = Math.max(12, (active().body_length_mm || 0) / state.summary.scale);
    const z = Math.min((w - 32) / Math.max(r - l, span * 0.6), (h - 24) / Math.max(b - t, span * 0.2));
    if (!(z > 0)) return false;
    g.translate(w / 2, h / 2);
    g.scale(z, z);
    g.translate(-(l + r) / 2, -(t + b) / 2);
    g.drawImage(img, 0, 0, video.width, video.height);
    const line = row.points ? row.axis : ov.line;
    if (line) {
      g.beginPath();
      for (const [x, y] of line) g.lineTo(x, y);
      g.lineWidth = 1.8 / z;
      g.strokeStyle = '#ffe2a8';
      if (row.status === 'suggested') g.setLineDash([4 / z, 2 / z]);
      g.stroke();
      g.setLineDash([]);
    }
    row.points?.forEach(([x, y], i) => {
      g.beginPath();
      g.arc(x, y, 8 / z, 0, Math.PI * 2);
      g.fillStyle = colors[i];
      g.fill();
      g.lineWidth = 1 / z;
      g.strokeStyle = '#fff';
      g.stroke();
      g.font = 'bold ' + 10 / z + 'px system-ui';
      g.fillStyle = 'white';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(i ? 'T' : 'H', x, y);
    });
    return true;
  }
  async function loadNeighbor(request, id, n) {
    let img;
    try {
      const [response, ov] = await Promise.all([
        api('frame', { frame: n }, true),
        api('overlay', { frame: n, arena: request.arena }),
      ]);
      if (request !== neighborRequest) return;
      img = await createImageBitmap(await response.blob());
      if (request !== neighborRequest) return;
      if (paintNeighbor(id, img, ov, data.rows[n])) $(id).dataset.ready = 'true';
      else text(id + 'Note', 'No position');
    } catch (e) {
      if (request === neighborRequest) text(id + 'Note', 'Preview unavailable');
    } finally {
      img?.close();
    }
  }
  let comparison = null;
  $('checkDirection').onclick = () => {
    stop();
    const pairs = data.direction_checks;
    const next = comparison == null ? pairs.findIndex(([, right]) => right >= current) : comparison + 1;
    comparison = next < 0 || next >= pairs.length ? 0 : next;
    $('compareFrames').checked = true;
    draw();
  };
  $('backNeighbors').onclick = () => {
    comparison = null;
    draw();
  };
  function neighbors() {
    const pairs = data.direction_checks || [];
    const busy = !!draftLine || !!placing || writing;
    if (!pairs[comparison] || !$('compareFrames').checked || playing) comparison = null;
    const pair = pairs[comparison];
    const targets = pair || [current - 1, current + 1];
    show('checkDirection', !!pairs.length);
    $('checkDirection').disabled = busy;
    text(
      'checkDirection',
      pair && pairs.length > 1
        ? 'Next pair · ' + (comparison + 1) + '/' + pairs.length
        : 'Check H/T · ' + pairs.length,
    );
    show('backNeighbors', !!pair);
    show('confirmNext', !pair);
    text(
      'reviewFrame',
      pair
        ? 'Possible H/T reversal'
        : 'Frame ' + current + ' · ' + (draftLine ? 'Draft' : status[$row().status]),
    );
    const on = $('compareFrames').checked;
    show('neighborStrip', on);
    $('layout').classList.toggle('withNeighbors', on);
    if (!on) {
      resetNeighbors();
      return;
    }
    const width = $('neighborPrevImage').clientWidth;
    const revision = data.state.revision;
    panels.forEach((id, i) => {
      $(id).disabled = busy || !data.rows[targets[i]];
    });
    $('confirmNext').disabled =
      busy || !!pair || $row().status !== 'suggested' || !$row().axis || current === last() || playing;

    if (
      neighborRequest?.frame === current &&
      neighborRequest.comparison === comparison &&
      neighborRequest.width === width &&
      neighborRequest.revision === revision &&
      neighborRequest.playing === playing
    )
      return;
    resetNeighbors();
    const request = (neighborRequest = {
      comparison,
      targets,
      frame: current,
      arena: data.state.arena,
      width,
      revision,
      playing,
    });
    panels.forEach((id, i) => {
      const n = targets[i],
        row = data.rows[n];
      text(
        id + 'Title',
        row
          ? (pair ? 'Inspect frame' : i ? 'Next' : 'Previous') + ' · ' + n + ' · ' + status[row.status]
          : i
            ? 'End of video'
            : 'Start of video',
      );
      text(id + 'Note', row ? (playing ? 'Pause to compare' : 'Loading…') : '—');
    });
    if (!playing)
      neighborTimer = setTimeout(() => {
        panels.forEach((id, i) => {
          const n = request.targets[i];
          if (data.rows[n]) loadNeighbor(request, id, n);
        });
      }, 140);
  }
  $('compareFrames').onchange = draw;
  panels.forEach(
    (id, i) =>
      ($(id).onclick = () => {
        if (neighborRequest) navigate(neighborRequest.targets[i]);
      }),
  );
  $('confirmNext').onclick = async () => {
    if (!available() || fetching || wanted !== null || $('confirmNext').disabled) return;
    const id = session,
      n = current;
    await confirmFrame();
    if (id === session && current === n && $row()?.status === 'manual') navigate(n + 1);
  };
  function rail() {
    const [g, w, h] = canvas('tipRail'),
      size = data.rows.length;
    const x = (i) => 8 + ((w - 16) * i) / Math.max(1, size - 1);
    const dark = document.documentElement.classList.contains('dark');
    const marked = keys();
    if (
      index.rail &&
      index.dark === dark &&
      index.rail.width === g.canvas.width &&
      index.rail.height === g.canvas.height
    ) {
      g.drawImage(index.rail, 0, 0, w, h);
    } else {
      const tones = {
        manual: '#916359',
        suggested: '#8b9aa8',
        blocked: '#bd5260',
        conflict: '#bd5260',
        review: '#c59d65',
        missing: '#9b9892',
      };
      g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--line');
      g.fillRect(8, 11, w - 16, 6);

      data.rows.forEach((r, i) => {
        if (!tones[r.status]) return;
        g.fillStyle = tones[r.status];
        g.fillRect(x(i) - 0.5, 11, Math.max(1, (w - 16) / size), 6);
      });
      g.fillStyle = '#bc8545';
      for (const i of index.issues) g.fillRect(x(i) - 1.5, 6, 3, 16);
      for (let i of marked) {
        g.save();
        g.translate(x(i), 14);
        g.rotate(Math.PI / 4);
        g.fillStyle = tones[data.rows[i].status];
        g.fillRect(-4.7, -4.7, 9.4, 9.4);
        g.restore();
      }
      index.rail = document.createElement('canvas');
      index.rail.width = g.canvas.width;
      index.rail.height = g.canvas.height;
      index.rail.getContext('2d').drawImage(g.canvas, 0, 0);
      index.dark = dark;
    }
    g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ink');
    g.fillRect(x(current) - 1, 2, 2, h - 4);
    text('tipStats', marked.length + ' marked · ' + index.suggested + ' suggested');
    text('nextIssue', 'Review · ' + index.issues.length);
    text('nextGap', 'Unmarked · ' + index.unmarked);
    $('nextIssue').disabled = !index.issues.length || writing;
    $('nextGap').disabled = !index.gaps.length || writing;
    $('keyPrev').disabled = !marked.some((i) => i < current);
    $('keyNext').disabled = !marked.some((i) => i > current);
  }
  function render() {
    const row = $row();
    if (!row) return;
    const hasKey = Object.hasOwn(data.state.keys, current);
    const issue = index.issueSet.has(current);
    text(
      'tipStatus',
      draftLine ? 'Unsaved draft' : issue && row.points ? 'Check fit' : status[row.status],
    );
    $('tipStatus').classList.toggle('alert', issue);
    $('tipStatus').classList.toggle('draft', !!draftLine);
    text(
      'tipSaved',
      writing ? 'Saving…' : draftLine ? '' : data.state.revision === '0' ? '' : 'Saved locally',
    );
    let hint = {
      unmarked: 'Click or drag A or B to set the head tip. You can also place both tips manually.',
      missing: 'No usable midline. Place both tips manually if visible. Matching stops here.',
      manual:
        row.head_index == null
          ? 'Tips saved here. Trace a full midline to guide nearby frames.'
          : 'Drag H or T to refine this keyframe. Nearby matches update automatically.',
      suggested:
        'From frame ' +
        row.anchors.join(' and ') +
        '. Drag either tip to refine it, or confirm to keep both.',
      review: 'Motion or shape changed abruptly. Check this frame before continuing.',
      blocked: 'Matching stops here. Remove this stop or mark both visible tips.',
      conflict: 'Nearby keyframes disagree. Review the direction before continuing.',
    }[row.status];
    if (row.axis_status === 'manual_curve')
      hint = 'Drag a point or the gold line to adjust the curve. Drag H or T to move a tip.';
    if (row.axis_status === 'guided_sections')
      hint =
        'Guide from frame ' +
        row.anchors.join(' and ') +
        '. Check the curve against the body before confirming.';
    if (row.axis_status === 'section_midpoints' && row.status === 'manual')
      hint = 'Drag the gold line to correct a bend. Drag H or T to refit through section midpoints.';
    if (draftLine)
      hint = draftLine.fixed
        ? 'Drag a point, click to add one or select a point and press Delete. H and T stay at the ends.'
        : 'Draw from head to tail, or click H, one or more midpoints, then T. Press Enter to save.';
    show('guideDraft', !!draftLine);
    show('placeOnly', !placing);
    for (const id of ['savedHistory', 'matchTools', 'editorExports', 'sectionLabel'])
      show(id, !draftLine);
    text('nodeCount', draftLine?.pts.length ?? 0);
    $('deleteNode').disabled =
      !draftLine || draftLine.selected <= 0 || draftLine.selected >= draftLine.pts.length - 1;
    $('redoNode').disabled = !draftLine?.redo.length;
    show('guideButtons', !draftLine && !placing);
    show('tipTools', !draftLine);
    show('clearGuide', !!data.state.guides[current] && !placing);
    $('midPoints').disabled = writing || !row.points || layer.mask !== 'ok';
    text('midPoints', row.axis ? 'Edit curve' : 'Add midpoints');
    $('traceAxis').disabled = writing || layer.mask !== 'ok';
    $('applyLine').disabled =
      writing ||
      !draftLine ||
      !!dragNode ||
      !draftLine.history.length ||
      draftLine.pts.length < 3 ||
      draftLine.pts.length > 50;
    $('undoNode').disabled = !draftLine?.history.length;
    if (placing)
      hint = placing.head ? 'Click the visible tail tip (T).' : 'Click the visible head tip (H).';
    text('tipHint', hint);
    text('placeTips', placing ? 'Cancel' : 'Place H & T');
    show('chooseEnd', !!ends() && !row.points && !placing && row.status !== 'blocked');
    show('pinTips', row.status === 'suggested' && !placing);
    $('pinTips').disabled = writing;
    $('swapTips').disabled = !row.points || !!placing || writing;
    $('tipBlock').disabled = writing || row.status === 'blocked';
    $('tipRemove').disabled = writing || !hasKey;
    $('tipUndo').disabled = writing || !past.length;
    $('tipRedo').disabled = writing || !future.length;
    for (let k of [
      'toggleTips',
      'placeTips',
      'headA',
      'headB',
      'tipRadius',
      'tipDir',
      'exportTips',
      'exportKeys',
    ])
      $(k).disabled = writing;
    $('exportAxes').disabled = writing || !index.edited;

    show('ghostLegend', ghosts());
    neighbors();
    rail();
    if (draftLine || writing || placing) lock(true);
  }
  function drawTips(g, z) {
    if (!data) return;
    if ((placing && placing.frame !== current) || (moving && moving.frame !== current)) cancel();
    const r = $row();
    if (!r) return;
    render();
    labelPoints = [];
    if (draftLine) {
      paintDraft(g, z);
      return;
    }
    if (handlesForFrame() && !placing && !moving) {
      for (const [x, y] of data.state.guides[current]) handle(g, z, x, y);
    }
    let pair = moving?.points || r.points,
      labels = ['H', 'T'];
    if (placing) pair = placing.head ? [placing.head] : null;
    else if (!pair && r.status !== 'blocked' && ends()) {
      pair = ends();
      labels = ['A', 'B'];
    }
    if (!pair) return;
    const dashed = !moving && !placing && r.status === 'suggested';
    const view = $('image');
    pair.forEach(([x, y], i) => {
      const c = labels[0] === 'A' ? '#514e4a' : colors[i];
      g.save();
      g.translate(x, y);
      g.scale(1 / z, 1 / z);
      const xs = (x - camera.x) * z + view.clientWidth / 2,
        ys = (y - camera.y) * z + view.clientHeight / 2;
      const sign = pair.length === 1 ? (i ? 1 : -1) : x < pair[1 - i][0] ? -1 : 1;
      const lx = Math.min(view.clientWidth - xs - 14, Math.max(14 - xs, sign * 23));
      const away = pair.length === 2 && y > pair[1 - i][1] ? 25 : -25;
      const ly = ys < 43 ? 25 : ys > view.clientHeight - 43 ? -25 : away;
      labelPoints[i] = [x + lx / z, y + ly / z];
      if (dashed) g.setLineDash([3, 2]);
      g.beginPath();
      g.moveTo(0, 0);
      g.lineTo(lx, ly);
      g.lineWidth = 1.7;
      g.strokeStyle = c;
      g.stroke();
      function spot(a, b, size, fill, border) {
        g.beginPath();
        g.arc(a, b, size, 0, 2 * Math.PI);
        g.fillStyle = fill;
        g.fill();
        g.strokeStyle = border;
        g.stroke();
      }
      spot(0, 0, 5, '#fffdf8', c);
      spot(lx, ly, 11, dashed ? '#fffdf8' : c, dashed ? c : '#fffdf8');
      g.fillStyle = dashed ? c : '#fffdf8';
      g.font = 'bold 12px system-ui';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(labels[i], lx, ly);
      g.restore();
    });
  }
  function key(e) {
    if (!data || document.querySelector('dialog[open]') || /INPUT|SELECT/.test(e.target.tagName))
      return false;
    if (writing && ['Escape', 'Enter', 'ArrowRight', 'ArrowLeft'].includes(e.key)) {
      e.preventDefault();
      return true;
    }
    if (placing && e.key !== 'Escape') return true;
    if (draftLine && e.key === 'Enter') {
      e.preventDefault();
      $('applyLine').click();
      return true;
    }
    if (draftLine && ['Backspace', 'Delete'].includes(e.key)) {
      e.preventDefault();
      $('deleteNode').click();
      return true;
    }
    if (e.key === 'Escape') {
      cancel();
      draw();
      return true;
    }
    if (draftLine && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      $(e.shiftKey ? 'redoNode' : 'undoNode').click();
      return true;
    }
    if (draftLine && e.code === 'Space') {
      e.preventDefault();
      if (!e.repeat) space = true;
      return true;
    }
    if (draftLine) return true;
    if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'x' && !e.repeat) {
      e.preventDefault();
      $('swapTips').click();
      return true;
    }
    if (
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      e.key.toLowerCase() === 'c' &&
      $('compareFrames').checked &&
      !e.repeat
    ) {
      e.preventDefault();
      $('confirmNext').click();
      return true;
    }
    if (!e.ctrlKey && !e.metaKey && !e.altKey && ['g', 'r'].includes(e.key.toLowerCase())) {
      e.preventDefault();
      $(e.key.toLowerCase() === 'r' ? 'nextIssue' : 'nextGap').click();
      return true;
    }
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      navigate(current + (e.key === 'ArrowRight' ? 1 : -1));
      return true;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      $(e.shiftKey ? 'tipRedo' : 'tipUndo').click();
      return true;
    }
    return false;
  }
  function exportTips() {
    const header =
      'recording,arena,source_frame,time_s,status,head_x_px,head_y_px,tail_x_px,tail_y_px,head_midline_index,anchor_frames,direction,radius,run_scope,practice,mm_per_px,identity,fit_status,edited_arc_mm,edited_chord_arc_ratio,adjusted';
    const safeLabel = (s) => (/^[=+@\-\t\r]/.test(s) ? "'" + s : s);
    const quote = (v) => '"' + String(v ?? '').replaceAll('"', '""') + '"';
    const csv = data.rows.map((r, i) =>
      [
        safeLabel(data.state.recording),
        safeLabel(active().id),
        i,
        rows[i][0],
        r.status,
        ...(r.points ? r.points.flat() : ['', '', '', '']),
        r.head_index,
        r.anchors.join(' '),
        data.state.direction,
        data.state.radius,
        state.summary.preview ? 'preview' : 'full',
        Number(!!state.config.demo),
        state.summary.scale,
        data.state.identity,
        r.axis_status,
        r.arc_px == null ? null : r.arc_px * state.summary.scale,
        r.ratio,
        Number(!!r.adjusted),
      ]
        .map(quote)
        .join(','),
    );
    saveFile(
      new Blob([[header, ...csv].join('\r\n') + '\r\n'], { type: 'text/csv' }),
      active().id + '-tips.csv',
    );
  }
  $('showSections').onchange = draw;
  $('compareRaw').onchange = draw;
  $('exportAxes').onclick = () => {
    const quote = (v) => '"' + String(v ?? '').replaceAll('"', '""') + '"';
    const lines = [
      'arena,source_frame,time_s,tip_status,fit_status,arc_px,arc_mm,chord_arc_ratio,point_index,x_px,y_px,practice,run_scope,identity',
    ];
    data.rows.forEach((r, i) => {
      if (!r.points) return;
      const common = [
        active().id,
        i,
        rows[i][0],
        r.status,
        r.axis_status,
        r.arc_px,
        r.arc_px != null ? r.arc_px * state.summary.scale : null,
        r.ratio,
      ];
      (r.axis || [null]).forEach((pt, j) =>
        lines.push(
          [
            ...common,
            pt ? j : null,
            ...(pt || [null, null]),
            Number(!!state.config.demo),
            state.summary.preview ? 'preview' : 'full',
            data.state.identity,
          ]
            .map(quote)
            .join(','),
        ),
      );
    });
    saveFile(
      new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' }),
      active().id + '-edited-midlines.csv',
    );
  };
  $('toggleTips').onclick = toggle;
  $('headA').onclick = () => pin(ends());
  $('headB').onclick = () => pin(ends().reverse());
  $('placeTips').onclick = place;
  $('swapTips').onclick = () => {
    const next = changes();
    next.keys[current] = [...$row().points].reverse();
    if (next.guides[current]) next.guides[current].reverse();
    else if ($row().axis_status === 'guided_sections')
      next.guides[current] = $row().axis.slice(1, -1).reverse();
    return write(next);
  };
  function confirmFrame() {
    const r = $row(),
      next = changes();
    next.keys[current] = r.points;
    if (r.axis_status === 'guided_sections') next.guides[current] = r.axis.slice(1, -1);
    return write(next);
  }
  $('pinTips').onclick = confirmFrame;
  $('tipBlock').onclick = () => pin(null);
  $('tipRemove').onclick = () => pin(undefined);
  $('tipDir').onchange = $('tipRadius').onchange = () =>
    write({ ...changes(), direction: $('tipDir').value, radius: +$('tipRadius').value });
  $('tipUndo').onclick = () => write(past.at(-1), 'undo');
  $('tipRedo').onclick = () => write(future.at(-1), 'redo');
  $('ghostTips').onchange = () => {
    stop();
    requestFrame(current);
  };
  $('exportTips').onclick = exportTips;
  $('exportKeys').onclick = () =>
    saveFile(
      new Blob([JSON.stringify(data.state, null, 2)], { type: 'application/json' }),
      active().id + '-keys.json',
    );
  function seekNext(list) {
    if (list.length) navigate(list.find((i) => i > current) ?? list[0]);
  }
  $('nextIssue').onclick = () => seekNext(index.issues);
  $('nextGap').onclick = () => seekNext(index.gaps);
  $('keyPrev').onclick = () =>
    navigate(
      keys()
        .filter((i) => i < current)
        .at(-1),
    );
  $('keyNext').onclick = () => navigate(keys().find((i) => i > current));
  $('tipRail').onclick = (e) => navigate(((e.offsetX - 8) / ($('tipRail').clientWidth - 16)) * last());
  return {
    locked: () => !!draftLine || writing || !!placing,
    refreshNeighbors: () => {
      if (data && layer) neighbors();
    },
    close,
    down,
    move,
    up,
    cancel,
    interruptDrag,
    key,
    ghosts,
    drawGhosts,
    draw: drawTips,
    restore,
    ratio,
    midline,
    hasEdits: () => !!index?.edited,
  };
}
