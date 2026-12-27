"""Manual visible head/tail tips with bounded, provisional temporal matching."""

import hashlib
import json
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


def closest(line, points):
    """Project onto polyline segments, allowing inward corrections along either end."""
    delta = np.diff(line, axis=0)
    denom = (delta * delta).sum(1).clip(min=1e-12)
    rel = np.asarray(points)[:, None, :] - line[:-1]
    u = ((rel * delta).sum(2) / denom).clip(0, 1)
    residual = np.linalg.norm(rel - u[:, :, None] * delta, axis=2)
    i = residual.argmin(1)
    return i + u[np.arange(2), i]


def sample_at(line, stations):
    return np.column_stack(
        [np.interp(stations, np.arange(len(line)), v) for v in line.T]
    )


def local_frame(line, stations):
    d = sample_at(line, stations + 2) - sample_at(line, stations - 2)
    norm = np.linalg.norm(d, axis=1)
    if (norm < 1e-6).any():
        return None
    u = d / norm[:, None]
    return np.stack([u, np.column_stack((-u[:, 1], u[:, 0]))], axis=1) * length(line)


def anchor(line, points):
    if not usable(line):
        return None
    tips = np.asarray(points)
    idx = closest(line, tips)
    order = int(idx[0] > idx[1])
    oriented = line[::-1] if order else line
    stations = 49 - idx if order else idx
    if stations[0] > 16 or stations[1] < 33:
        return None
    residual = tips - sample_at(oriented, stations)
    if np.linalg.norm(residual, axis=1).max() > 0.14 * length(line):
        return None
    m = local_frame(oriented, stations)
    if m is None:
        return None
    off = np.einsum("ijk,ik->ij", m, residual) / length(line) ** 2
    return order, np.column_stack([stations, off])


def resample(path):
    arc = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], 50), arc, col) for col in path.T]
    )


def inside(path, mask):
    xy = np.rint(path).astype(int)
    if (xy < 0).any() or (xy >= mask.shape[::-1]).any():
        return False
    return mask[xy[:, 1], xy[:, 0]].all()


def contained(path, mask):
    steps = max(
        1, int(np.ceil(2 * np.linalg.norm(np.diff(path, axis=0), axis=1).max()))
    )
    dense = np.linspace(path[:-1], path[1:], steps + 1).reshape(-1, 2)
    return inside(dense, mask)


def corrected(raw, points, mask):
    """In crop coordinates, trim the old ends and smoothly enforce exact H/T constraints."""
    points = np.asarray(points, dtype=float)
    if not inside(points, mask):
        return None, "outside_mask"
    if raw is None:
        return None, "no_midline"
    idx = closest(raw, points)
    if idx[0] > idx[1]:
        raw = raw[::-1]
        idx = 49 - idx
    if np.allclose(raw[[0, -1]], points, atol=1e-6, rtol=0) and contained(raw, mask):
        return raw.copy(), "oriented"
    if idx[1] - idx[0] >= 5:
        u = np.linspace(0, 1, 150)
        curve = sample_at(raw, idx[0] + u * (idx[1] - idx[0]))
        diff = points - curve[[0, -1]]
        for end, dist in enumerate([u, 1 - u]):
            span = np.clip(
                2.2 * np.linalg.norm(diff[end]) / max(1, length(curve)), 0.16, 0.47
            )
            w = np.clip(1 - dist / span, 0, 1)
            curve += diff[end] * (w * w * (3 - 2 * w))[:, None]
        path = resample(curve)
        path[[0, -1]] = points
        if contained(path, mask):
            return path, "refit"
    # Fall back to a mask-constrained route biased towards the original axis.
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from skimage.graph import route_through_array

    seeds = np.ones_like(mask, dtype=np.uint8)
    cv2.polylines(seeds, [np.rint(raw).astype(np.int32)], False, 0, 1)
    away = cv2.distanceTransform(seeds, cv2.DIST_L2, 5)
    radius = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    cost = np.where(mask, 1 + (away + radius.max()) / (1 + radius), np.inf)
    start, end = np.rint(points[:, ::-1]).astype(int)
    try:
        chain, total = route_through_array(
            cost, tuple(start), tuple(end), fully_connected=True
        )
    except ValueError:
        return None, "no_route"
    if not np.isfinite(total) or len(chain) < 3:
        return None, "no_route"
    coords = np.array(chain, dtype=float)[:, ::-1]
    for sigma in (2.0, 1.0, 0.0):
        smooth = (
            gaussian_filter1d(coords, sigma, axis=0, mode="nearest")
            if sigma
            else coords.copy()
        )
        smooth[[0, -1]] = points
        path = resample(smooth)
        if contained(path, mask):
            return path, "mask_route"
    return None, "no_route"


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
        stations = off[:, 0]
        m = local_frame(line, stations)
        if m is None:
            result[j] = blank("review")
            continue
        pair = sample_at(line, stations) + np.einsum("ij,ijk->ik", off[:, 1:], m)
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
    if body.get("saved_only") and not state["keys"]:
        return {}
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
    from read_reuse import decode

    # Resolve the nearest keyframes first. Follow the previous endpoint if a
    # branching skeleton jumps, but never move an explicit user mark.
    frames = sorted(
        (i for i, r in enumerate(result) if r["points"] is not None),
        key=lambda i: min(abs(i - a) for a in result[i]["anchors"]),
    )
    for i in frames:
        item = result[i]
        record = db.execute(
            "SELECT * FROM observations WHERE arena=? AND source_frame=?", (arena, i)
        ).fetchone()
        mask, _, raw = decode(record)
        item["axis_status"] = "no_mask"
        if mask is None:
            continue
        origin = np.array([record["x0"], record["y0"]])
        pair = np.asarray(item["points"]) - origin
        if item["status"] == "suggested":
            size = length(lines[i])
            if len(item["anchors"]) == 1:
                k = i + int(np.sign(item["anchors"][0] - i))
                if result[k]["points"] is None:
                    result[i] = blank("review")
                    continue
                prior = np.array(result[k]["points"]) - origin
                mid = np.median(lines[i][12:-12], 0) - np.median(lines[k][12:-12], 0)
                predicted = prior + mid
                jumps = np.linalg.norm(pair - predicted, axis=1) > 0.14 * size
                if jumps.any():
                    pair[jumps] = predicted[jumps]
                    item["adjusted"] = True
            for pt in pair:
                if inside(pt[None, :], mask):
                    continue
                # Only nudge suggestions just outside the pixel mask.
                y, x = np.nonzero(mask)
                if not len(x):
                    break
                distances = (x - pt[0]) ** 2 + (y - pt[1]) ** 2
                j = distances.argmin()
                if distances[j] <= max(2.0, 0.025 * size) ** 2:
                    pt[:] = [x[j], y[j]]
                    item["adjusted"] = True
            if not inside(pair, mask) or np.linalg.norm(pair[0] - pair[1]) < 0.2 * size:
                result[i] = blank("review")
                continue
            item["points"] = (pair + origin).tolist()
        path, how = corrected(None if raw is None else raw - origin, pair, mask)
        item["axis_status"] = how
        if path is not None:
            path += origin
            path[[0, -1]] = item["points"]
            arc = length(path)
            item.update(
                axis=path.tolist(),
                arc_px=arc,
                ratio=float(np.linalg.norm(path[-1] - path[0]) / arc),
            )
    state["fit_version"] = "tip-refit-1"
    if change is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = file.with_suffix(".tmp")
        temp.write_text(json.dumps(state, allow_nan=False, indent=2), encoding="utf-8")
        temp.replace(file)
    return dict(state=state, rows=result)
