"""Manual visible head/tail tips with bounded, provisional temporal matching."""

import hashlib
import json
import math
import re
import secrets
from pathlib import Path

import numpy as np

SCHEMA = "nutus.tip-keyframes.v1"


def normalize(keys, count, width, height):
    if not isinstance(keys, dict):
        raise ValueError("Invalid tip keyframes.")
    out = {}
    for key, pair in keys.items():
        if not re.fullmatch(r"0|[1-9][0-9]*", key) or not 0 <= int(key) < count:
            raise ValueError("Invalid keyframe number.")
        if pair is not None:
            points = np.asarray(pair, dtype=float)
            if (
                points.shape != (2, 2)
                or not np.isfinite(points).all()
                or (points < 0).any()
                or (points >= [width, height]).any()
                or np.linalg.norm(points[0] - points[1]) < 1
            ):
                raise ValueError("Place two distinct tips inside the image.")
            pair = points.tolist()
        out[int(key)] = pair
    return out


def length(line):
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def usable(line):
    if line is None or line.shape != (50, 2) or not np.isfinite(line).all():
        return False
    size = length(line)
    return size > 2 and np.linalg.norm(line[0] - line[-1]) >= 0.40 * size


def step(prev, cur):
    """Score both orders in a centered coordinate system; do not orient by travel."""
    a, b = length(prev), length(cur)
    unit = (a + b) / 2
    offset = cur.mean(0) - prev.mean(0)
    if min(a, b) / max(a, b) < 0.72 or np.linalg.norm(offset) > 0.35 * unit:
        return None
    diff = np.linalg.norm(np.stack((cur, cur[::-1])) - prev - offset, axis=2)
    costs = diff.mean(1) / unit
    choice = int(np.argmin(costs))
    if (
        costs[choice] > 0.15
        or abs(costs[0] - costs[1]) < 0.08
        or max(diff[choice, 0], diff[choice, -1]) > 0.30 * unit
    ):
        return None
    return choice


def basis(line):
    # Stable local end tangents over the outer four segments of a sampled midline.
    direction = line[[0, -1]] - line[[4, -5]]
    norm = np.linalg.norm(direction, axis=1)
    if (norm < 1e-6).any():
        return None
    u = direction / norm[:, None]
    return np.stack([u, np.column_stack((-u[:, 1], u[:, 0]))], axis=1) * length(line)


def anchor(line, points):
    if not usable(line):
        return None
    tips = np.asarray(points)
    ends = line[[0, -1]]
    costs = np.linalg.norm(np.stack([ends, ends[::-1]]) - tips, axis=2)
    order = int(np.argmin(costs.sum(1)))
    if abs(costs[0].sum() - costs[1].sum()) < 0.18 * length(line) or max(
        costs[order]
    ) > 0.22 * length(line):
        return None
    oriented = line[::-1] if order else line
    m = basis(oriented)
    if m is None:
        return None
    offsets = np.einsum("ijk,ik->ij", m, tips - oriented[[0, -1]]) / length(line) ** 2
    return order, offsets


def match(
    lines, keys, *, radius=15, direction="both", breaks=(), times=None, bounds=None
):
    """Manual keys override estimates. A null key is an explicit barrier."""
    if (
        type(radius) is not int
        or not 0 <= radius <= 150
        or direction not in ("both", "forward", "backward")
    ):
        raise ValueError("Choose a range of 0 to 150 frames and a valid direction.")
    if times is None:
        times = range(len(lines))

    def blank(status):
        return dict(status=status, points=None, anchors=[], head_index=None)

    result = [blank("missing" if line is None else "unmarked") for line in lines]
    proposals = {}
    moves = {"both": (-1, 1), "forward": (1,), "backward": (-1,)}[direction]
    for i in sorted(keys):
        pair = keys[i]
        if pair is None:
            result[i] = blank("blocked")
            continue
        seed = anchor(lines[i], pair)
        result[i] = dict(
            status="manual",
            points=pair,
            anchors=[i],
            head_index=seed[0] * 49 if seed else None,
        )
        if seed is None:
            continue
        for move in moves:
            order, off = seed
            for dist in range(1, radius + 1):
                j = i + dist * move
                if not 0 <= j < len(lines) or j in keys or lines[j] is None:
                    break
                last = j - move
                flip = (
                    step(lines[last], lines[j])
                    if usable(lines[j]) and max(last, j) not in breaks
                    else None
                )
                if flip is None:
                    result[j] = blank("review")
                    break
                order ^= flip
                proposals.setdefault(j, []).append((i, order, off))
    for j, choices in proposals.items():
        left, order, off = choices[0]
        anchors = [left]
        if len(choices) == 2:
            right, other, off2 = choices[1]
            anchors.append(right)
            if order != other:
                result[j] = blank("conflict") | dict(anchors=anchors)
                continue
            weight = (times[j] - times[left]) / (times[right] - times[left])
            off = (1 - weight) * off + weight * off2
        line = lines[j][::-1] if order else lines[j]
        m = basis(line)
        if m is None:
            result[j] = blank("review")
            continue
        pair = line[[0, -1]] + np.einsum("ij,ijk->ik", off, m)
        if np.linalg.norm(pair[0] - pair[1]) < 0.2 * length(line) or (
            bounds is not None and ((pair < 0).any() or (pair >= bounds).any())
        ):
            result[j] = blank("review")
            continue
        result[j] = dict(
            status="suggested",
            points=pair.tolist(),
            anchors=anchors,
            head_index=order * 49,
        )
    return result


def review(db, folder, arena, body):
    """Store only explicit edits in a sidecar bound to this run and the tracked midlines."""
    meta = json.loads(db.execute("SELECT json FROM metadata").fetchone()[0])
    if arena not in meta["arena_ids"]:
        raise ValueError("Choose an arena from this run.")
    bounds = [meta["native_width"], meta["native_height"]]
    lines = []
    times = []
    breaks = set()
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    query = """SELECT source_frame,time_s,break_before,centerline_status,centerline
             FROM observations WHERE arena=? ORDER BY source_frame"""
    for i, row in enumerate(db.execute(query, (arena,))):
        frame, t, cut, status, data = row
        if i != frame or (times and times[-1] >= t):
            raise ValueError(
                "Tip matching needs consecutive frames and increasing times."
            )
        digest.update(repr((frame, t, cut, status)).encode())
        digest.update(data or b"")
        if cut or (times and meta.get("fps") and t - times[-1] > 2.5 / meta["fps"]):
            breaks.add(i)
        times.append(t)
        lines.append(
            np.frombuffer(data, dtype="<f4").reshape(50, 2).astype(float)
            if status == "ok" and data
            else None
        )
    if not lines:
        raise ValueError("No frames for this arena.")
    digest.update(arena.encode())
    identity = digest.hexdigest()
    # Use a safe name even for imported arena IDs.
    file = Path(folder) / ("tips-" + identity[:24] + ".json")
    state = (
        json.loads(file.read_text(encoding="utf-8"))
        if file.exists()
        else dict(
            schema=SCHEMA,
            identity=identity,
            arena=arena,
            recording=meta.get("recording_id"),
            source_sha256=meta.get("input_sha256", {}).get("video"),
            coords="source pixel indices, x right and y down",
            labels=["head_tip", "tail_tip"],
            keys={},
            radius=15,
            direction="both",
            revision="0",
        )
    )
    if state["identity"] != identity or state["schema"] != SCHEMA:
        raise ValueError("The saved keyframes belong to another run.")
    change = body.get("change")
    if change is not None:
        if state["revision"] != body.get("revision"):
            raise ValueError("Keyframes changed elsewhere. Reopen the tip editor.")
        if not isinstance(change, dict):
            raise ValueError("Invalid keyframe edit.")
        state.update(
            keys=change["keys"],
            direction=change["direction"],
            radius=change["radius"],
            revision=secrets.token_hex(8),
        )
    keys = normalize(state["keys"], len(lines), *bounds)
    result = match(
        lines,
        keys,
        direction=state["direction"],
        radius=state["radius"],
        times=times,
        breaks=breaks,
        bounds=bounds,
    )
    if change is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = file.with_suffix(".tmp")
        temp.write_text(json.dumps(state, allow_nan=False, indent=2), encoding="utf-8")
        temp.replace(file)
    return dict(state=state, rows=result)
