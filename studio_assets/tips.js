'use strict';

// This editor only changes the per-arena sidecar. All points use source image indices.
function createTipEditor() {
  let session = 0,
    data = null,
    writing = false,
    placing = null,
    moving = null,
    past = [],
    future = [];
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
    show('fitInfo', edited);
    if (edited) {
      const why = {
        outside_mask: 'A tip is outside the mask. Adjust it to refit.',
        no_route: 'No connected path through this mask.',
        no_mask: 'No usable mask.',
        no_midline: 'No original midline to refit.',
      };
      text(
        'fitInfo',
        r.axis
          ? (r.status === 'manual' ? 'Edited' : 'Suggested') +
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
    if (!$('showAxis').checked || !layer?.line) return;
    if (!row?.points && !moving) {
      stroke(layer.line, '#e7cb95', false, 2.3);
      return;
    }
    if ($('compareRaw').checked) {
      g.save();
      g.setLineDash([5 / factor(), 5 / factor()]);
      stroke(layer.line, '#f8f7f0', false, 1.5);
      g.restore();
    }
    if (moving) {
      // Live preview only. The saved path is recomputed inside the mask.
      const line = row.axis || (row.head_index === 49 ? [...layer.line].reverse() : layer.line);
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
    applied = keep ? data : null;
    show('tipCompareWrap', false);
    show('fitInfo', false);
    session++;
    data = placing = moving = null;
    past = [];
    future = [];
    writing = false;
    show('tipTrack', false);
    show('tipPanel', false);
    show('normalResults', true);
    text('toggleTips', 'Edit head & tail');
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
      data = response;
      applied = data;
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
    if (pair === undefined) delete next.keys[current];
    else next.keys[current] = pair;
    return write(next);
  }
  function cancel() {
    placing = moving = null;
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
    if (dist[i] > 14) return false;
    if (!r.points) {
      pin(i ? [points[1], points[0]] : points);
      return true;
    }
    moving = {
      i,
      frame: current,
      points: structuredClone(points),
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
    if (!moving) return false;
    moving.points[moving.i] = movedPosition(e, moving);
    moving.changed = true;
    draw();
    return true;
  }
  function up(e) {
    if (!moving) return false;
    const m = moving;
    cancel();
    if (m.frame === current && m.changed) {
      m.points[m.i] = movedPosition(e, m);
      pin(m.points);
    } else draw();
    return true;
  }
  function drawGhosts(g, stroke) {
    if (!ghosts() || !layer.ghosts) return;
    g.save();
    g.globalAlpha = 0.72;
    g.setLineDash([5 / factor(), 4 / factor()]);
    layer.ghosts.forEach((cs, i) => cs.forEach((c) => stroke(c, i ? '#a17a39' : '#536989', true, 1.7)));
    g.restore();
  }
  function rail() {
    const [g, w, h] = canvas('tipRail'),
      size = data.rows.length;
    const x = (i) => 8 + ((w - 16) * i) / Math.max(1, size - 1);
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
    let count = 0;
    data.rows.forEach((r, i) => {
      if (r.status === 'suggested') count++;
      if (!tones[r.status]) return;
      g.fillStyle = tones[r.status];
      g.fillRect(x(i) - 0.5, 11, Math.max(1, (w - 16) / size), 6);
    });
    const marked = keys();
    for (let i of marked) {
      g.save();
      g.translate(x(i), 14);
      g.rotate(Math.PI / 4);
      g.fillStyle = tones[data.rows[i].status];
      g.fillRect(-4.7, -4.7, 9.4, 9.4);
      g.restore();
    }
    g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ink');
    g.fillRect(x(current) - 1, 2, 2, h - 4);
    text('tipStats', marked.length + ' marked · ' + count + ' suggested');
    $('keyPrev').disabled = !marked.some((i) => i < current);
    $('keyNext').disabled = !marked.some((i) => i > current);
  }
  function render() {
    const row = $row();
    if (!row) return;
    const hasKey = Object.hasOwn(data.state.keys, current);
    text('tipStatus', status[row.status]);
    text('tipSaved', writing ? 'Saving…' : data.state.revision === '0' ? '' : 'Saved locally');
    let hint = {
      unmarked: 'Choose which end is the head, or place both tips on the image.',
      missing: 'No usable midline. Place both tips manually if visible. Matching stops here.',
      manual:
        row.head_index == null
          ? 'Saved on this frame only. The midline cannot support a reliable match.'
          : 'Drag H or T to refine this keyframe. Nearby matches update automatically.',
      suggested:
        'From frame ' +
        row.anchors.join(' and ') +
        '. Drag either tip to refine it, or confirm to keep both.',
      review: 'Motion or shape changed abruptly. Check this frame before continuing.',
      blocked: 'Matching stops here. Remove this stop or mark both visible tips.',
      conflict: 'Nearby keyframes disagree. Review the direction before continuing.',
    }[row.status];
    if (placing)
      hint = placing.head ? 'Click the visible tail tip (T).' : 'Click the visible head tip (H).';
    text('tipHint', hint);
    text('placeTips', placing ? 'Cancel' : 'Place H & T');
    show('chooseEnd', !!ends() && !row.points && !placing && row.status !== 'blocked');
    show('pinTips', row.status === 'suggested' && !placing);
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
    $('exportAxes').disabled = writing || !data.rows.some((r) => r.points);
    show('ghostLegend', ghosts());
    rail();
  }
  function drawTips(g, z) {
    if (!data) return;
    if ((placing && placing.frame !== current) || (moving && moving.frame !== current)) cancel();
    const r = $row();
    if (!r) return;
    render();
    labelPoints = [];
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
    if (e.key === 'Escape') {
      cancel();
      draw();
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
  $('swapTips').onclick = () => pin([...$row().points].reverse());
  $('pinTips').onclick = () => pin($row().points);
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
  $('keyPrev').onclick = () =>
    navigate(
      keys()
        .filter((i) => i < current)
        .at(-1),
    );
  $('keyNext').onclick = () => navigate(keys().find((i) => i > current));
  $('tipRail').onclick = (e) => navigate(((e.offsetX - 8) / ($('tipRail').clientWidth - 16)) * last());
  return {
    close,
    down,
    move,
    up,
    cancel,
    key,
    ghosts,
    drawGhosts,
    draw: drawTips,
    restore,
    ratio,
    midline,
    hasEdits: () => !!(data || applied)?.rows.some((r) => r.points),
  };
}
