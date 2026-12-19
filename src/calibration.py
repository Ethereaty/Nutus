from pathlib import Path
import argparse
import datetime
import json
import math
import os
import warnings

import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import simpledialog, messagebox
    _TK_AVAILABLE = True
except Exception:
    tk = None
    simpledialog = None
    messagebox = None
    _TK_AVAILABLE = False


_IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
    ".ppm", ".pgm", ".pnm", ".gif"
}
_VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg",
    ".mpeg", ".wmv", ".flv", ".ts", ".mts"
}


def _ensure_positive_finite(name, value):
    try:
        v = float(value)
    except Exception as exc:
        raise ValueError(
            f"Invalid {name}: expected a positive finite number, got {value!r}."
        ) from exc
    if not math.isfinite(v) or v <= 0:
        raise ValueError(
            f"Invalid {name}: expected a positive finite number, got {value!r}."
        )
    return v


def _validate_point_in_image(name, x, y, width, height):
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"Invalid {name}: coordinates must be finite numbers.")
    if x < 0 or y < 0 or x >= width or y >= height:
        raise ValueError(
            f"Invalid {name}: point ({x:g}, {y:g}) is outside the frame "
            f"(width {width}, height {height})."
        )


def _parse_points_arg(points_arg):
    if points_arg is None:
        return None
    items = list(points_arg)
    if not items:
        return []

    plain_numbers = True
    for item in items:
        if not isinstance(item, str) or "," in item or " " in item.strip():
            plain_numbers = False
            break

    if plain_numbers:
        if len(items) % 2 != 0:
            raise ValueError(
                "Invalid --points: an odd number of flattened coordinates was provided. "
                "Provide X,Y pairs (for example, --points 10,20 30,40) or an even "
                "number of X Y values."
            )
        try:
            vals = [float(v) for v in items]
        except Exception as exc:
            raise ValueError(
                "Invalid --points: all coordinate values must be numbers."
            ) from exc
        pts = []
        for i in range(0, len(vals), 2):
            pts.append((vals[i], vals[i + 1]))
        return pts

    pts = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, str):
            raise ValueError(f"Invalid --points entry {idx}: expected X,Y text.")
        s = item.strip()
        if not s:
            continue
        parts = s.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(
                f"Invalid --points entry {idx} ({item!r}): expected X,Y "
                "(for example, 123.4,56.7)."
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
        except Exception as exc:
            raise ValueError(
                f"Invalid --points entry {idx} ({item!r}): X and Y must be numbers."
            ) from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(
                f"Invalid --points entry {idx} ({item!r}): X and Y must be finite numbers."
            )
        pts.append((x, y))
    return pts


def _fit_circle(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("At least three rim points are required to fit a circle.")
    x = pts[:, 0]
    y = pts[:, 1]
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank < 3:
        raise ValueError("the points are collinear or too close together")
    cx = float(sol[0])
    cy = float(sol[1])
    c = float(sol[2])
    r2 = c + cx * cx + cy * cy
    if not math.isfinite(r2) or r2 <= 0:
        raise ValueError("the fitted circle has an invalid radius")
    r = math.sqrt(r2)
    residuals = np.hypot(x - cx, y - cy) - r
    return cx, cy, r, residuals


def _finalize_line_measurements(measurements):
    if not measurements:
        raise ValueError("At least one line measurement is required.")
    vals = np.asarray([float(m["mm_per_px"]) for m in measurements], dtype=np.float64)
    final = float(np.mean(vals))
    deviations = vals - final
    mad = float(np.median(np.abs(deviations)))
    out_measurements = []
    for idx, m in enumerate(measurements, start=1):
        dev = float(m["mm_per_px"] - final)
        out_measurements.append({
            "index": int(idx),
            "p1_px": [float(m["x1"]), float(m["y1"])],
            "p2_px": [float(m["x2"]), float(m["y2"])],
            "pixel_length": float(m["pixel_length"]),
            "length_mm": float(m["length_mm"]),
            "mm_per_px": float(m["mm_per_px"]),
            "deviation_mm_per_px": dev,
            "deviation_percent": float(100.0 * dev / final) if final != 0 else None
        })
    residual = {
        "median_absolute_deviation_mm_per_px": mad,
        "median_absolute_deviation_percent": float(100.0 * mad / final) if final != 0 else None
    }
    return final, out_measurements, residual


def _finalize_dish(points, diameter_mm):
    diameter_mm = _ensure_positive_finite("--diameter-mm", diameter_mm)
    cx, cy, r, residuals = _fit_circle(points)
    diam_px = 2.0 * r
    mm_per_px = diameter_mm / diam_px
    rms = float(np.sqrt(np.mean(np.square(residuals))))
    max_abs = float(np.max(np.abs(residuals)))
    measurements = {
        "diameter_mm": float(diameter_mm),
        "diameter_px": float(diam_px),
        "radius_px": float(r),
        "center_px": [float(cx), float(cy)],
        "points_px": [[float(x), float(y)] for x, y in points],
        "radial_residuals_px": [float(v) for v in residuals]
    }
    residual = {
        "rms_radial_px": rms,
        "max_abs_radial_px": max_abs,
        "rms_radial_percent_of_radius": float(100.0 * rms / r) if r != 0 else None
    }
    return float(mm_per_px), measurements, residual


def _calibrate_checkerboard(image, cols, rows, square_mm):
    if cols < 2 or rows < 2:
        raise ValueError(
            "--grid COLS ROWS must each be at least 2 for adjacent-distance "
            "checkerboard calibration."
        )
    square_mm = _ensure_positive_finite("--square-mm", square_mm)

    h, w = image.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1600:
        target = 1600.0
        scale = target / max_dim
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        sx = new_w / float(w)
        sy = new_h / float(h)
    else:
        small = image
        sx = 1.0
        sy = 1.0

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if not hasattr(cv2, "findChessboardCornersSB"):
        raise RuntimeError(
            "This OpenCV build does not provide cv2.findChessboardCornersSB. "
            "Install a newer opencv-python-headless package."
        )

    flags_exhaustive = 0
    if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
        flags_exhaustive |= cv2.CALIB_CB_EXHAUSTIVE
    if hasattr(cv2, "CALIB_CB_ACCURACY"):
        flags_exhaustive |= cv2.CALIB_CB_ACCURACY

    corners = None
    errors = []
    for flags in (flags_exhaustive, 0):
        try:
            ok, c = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        except Exception as exc:
            errors.append(str(exc))
            continue
        if ok and c is not None:
            corners = c.reshape(-1, 2).astype(np.float64)
            break

    if corners is None:
        detail = f" Details: {'; '.join(errors)}" if errors else ""
        raise ValueError(
            f"Checkerboard pattern with {cols} x {rows} inner corners was not found "
            f"in the selected frame. Check --grid, lighting, focus, and that the full "
            f"board is visible.{detail}"
        )

    corners[:, 0] /= sx
    corners[:, 1] /= sy

    horizontal = []
    vertical = []
    for r in range(rows):
        for c in range(cols - 1):
            i1 = r * cols + c
            i2 = r * cols + c + 1
            horizontal.append(float(np.linalg.norm(corners[i1] - corners[i2])))
    for r in range(rows - 1):
        for c in range(cols):
            i1 = r * cols + c
            i2 = (r + 1) * cols + c
            vertical.append(float(np.linalg.norm(corners[i1] - corners[i2])))

    horizontal = np.asarray(horizontal, dtype=np.float64)
    vertical = np.asarray(vertical, dtype=np.float64)
    if horizontal.size == 0 or vertical.size == 0:
        raise ValueError(
            "Checkerboard calibration needs at least two inner corners in each direction."
        )

    med_h = float(np.median(horizontal))
    med_v = float(np.median(vertical))
    if med_h <= 0 or med_v <= 0:
        raise ValueError(
            "Checkerboard detection produced zero or invalid neighbor spacing. "
            "Use a clearer frame or check --grid."
        )

    median_neighbor_px = 0.5 * (med_h + med_v)
    mm_per_px = square_mm / median_neighbor_px

    measurements = {
        "grid_cols": int(cols),
        "grid_rows": int(rows),
        "square_mm": float(square_mm),
        "corners_count": int(corners.shape[0]),
        "corners_px": corners.tolist(),
        "median_horizontal_neighbor_px": med_h,
        "median_vertical_neighbor_px": med_v,
        "median_neighbor_px": float(median_neighbor_px),
        "horizontal_neighbor_count": int(horizontal.size),
        "vertical_neighbor_count": int(vertical.size),
        "reduced_scale_x": float(sx),
        "reduced_scale_y": float(sy)
    }
    residual = {
        "horizontal_median_absolute_deviation_px": float(
            np.median(np.abs(horizontal - med_h))
        ),
        "vertical_median_absolute_deviation_px": float(
            np.median(np.abs(vertical - med_v))
        ),
        "horizontal_mm_per_px": float(square_mm / med_h),
        "vertical_mm_per_px": float(square_mm / med_v),
        "final_minus_horizontal_mm_per_px": float(mm_per_px - square_mm / med_h),
        "final_minus_vertical_mm_per_px": float(mm_per_px - square_mm / med_v)
    }
    return float(mm_per_px), measurements, residual


def _decode_image(path):
    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError(f"Input file is empty: {path!r}.")
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _decode_video_frame(path, frame_index):
    try:
        import av
    except Exception as exc:
        raise RuntimeError(
            "PyAV is required to read video frames. Install PyAV "
            "(for example, 'pip install av') or provide an image input."
        ) from exc

    try:
        container = av.open(path)
    except Exception as exc:
        raise ValueError(
            f"Could not open input as a video: {path!r}. Use a supported video "
            f"file or an image file. Details: {exc}"
        ) from exc

    try:
        if not container.streams.video:
            raise ValueError(f"Input video has no video stream: {path!r}.")
        stream = container.streams.video[0]
        for i, frame in enumerate(container.decode(stream)):
            if i == frame_index:
                return frame.to_ndarray(format="bgr24")
        raise ValueError(
            f"Frame {frame_index} was not found in {path!r}. Frames are zero-based; "
            f"try a smaller --frame value."
        )
    finally:
        container.close()


def _load_frame(path, frame_index):
    ext = os.path.splitext(path)[1].lower()

    if ext in _IMAGE_EXTS:
        img = _decode_image(path)
        if img is None:
            raise ValueError(
                f"Could not decode image {path!r}. Check that the file is a valid "
                f"image and that OpenCV supports its format."
            )
        if frame_index != 0:
            raise ValueError(
                f"Image input contains only frame 0, but --frame {frame_index} "
                f"was requested. Use --frame 0 for images."
            )
        return img

    if ext in _VIDEO_EXTS:
        return _decode_video_frame(path, frame_index)

    if frame_index == 0:
        img = _decode_image(path)
        if img is not None:
            return img

    try:
        return _decode_video_frame(path, frame_index)
    except Exception as video_error:
        img = _decode_image(path)
        if img is not None:
            if frame_index != 0:
                raise ValueError(
                    f"Image input contains only frame 0, but --frame {frame_index} "
                    f"was requested. Use --frame 0 for images."
                )
            return img
        raise ValueError(
            f"Could not read {path!r} as a video or image. For images use a valid "
            f"image file; for videos ensure PyAV can decode it. Details: {video_error}"
        ) from video_error


def _make_output(method, frame_idx, mm_per_px, measurements, residual, width, height):
    return {
        "method": method,
        "frame": int(frame_idx),
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mm_per_px": float(mm_per_px),
        "measurements": measurements,
        "residual": residual,
        "dimensions": {"width": int(width), "height": int(height)}
    }


def _write_json_no_overwrite(path, data):
    try:
        with open(path, "x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    except FileExistsError as exc:
        raise ValueError(
            f"Output file already exists: {path!r}. Choose a new --out path; "
            f"existing files are never overwritten."
        ) from exc
    except OSError as exc:
        raise ValueError(f"Could not write output file {path!r}: {exc}") from exc


def load_scale(calibration_path_or_None=None, manual_float_or_None=None, required=True):
    cal_scale = None
    if calibration_path_or_None is not None:
        path = os.fspath(calibration_path_or_None)
        if not os.path.isfile(path):
            raise ValueError(
                f"Calibration JSON not found: {path!r}. Provide an existing file "
                f"or omit the calibration path."
            )
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            raise ValueError(
                f"Could not read calibration JSON {path!r}: {exc}. "
                f"Check the file path and JSON syntax."
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"Calibration JSON {path!r} must contain a JSON object with an "
                f"'mm_per_px' field."
            )
        if "mm_per_px" not in data:
            raise ValueError(
                f"Calibration JSON {path!r} is missing the required 'mm_per_px' field."
            )
        cal_scale = _ensure_positive_finite(
            "mm_per_px in calibration JSON", data["mm_per_px"]
        )

    manual_scale = None
    if manual_float_or_None is not None:
        try:
            manual_scale = _ensure_positive_finite(
                "manual mm_per_px", manual_float_or_None
            )
        except ValueError as exc:
            if cal_scale is None:
                raise
            warnings.warn(
                f"Ignoring invalid manual mm_per_px because the JSON calibration "
                f"is authoritative: {exc}",
                RuntimeWarning
            )

    if cal_scale is not None:
        if manual_scale is not None:
            rel = abs(manual_scale - cal_scale) / cal_scale
            if rel > 0.02:
                warnings.warn(
                    f"Manual mm_per_px ({manual_scale:g}) differs from "
                    f"JSON-authoritative mm_per_px ({cal_scale:g}) by "
                    f"{rel * 100:.1f}% (threshold 2%). Using the JSON value.",
                    RuntimeWarning
                )
        return cal_scale

    if manual_scale is not None:
        return manual_scale

    if required:
        raise ValueError(
            "A calibration scale is required. Provide a calibration JSON with an "
            "'mm_per_px' field or a positive manual mm_per_px value."
        )
    return None


def add_arguments(parser):
    parser.add_argument(
        "--input", required=True,
        help="Path to input video or image file."
    )
    parser.add_argument(
        "--frame", type=int, default=0,
        help="Zero-based frame index. Images use frame 0."
    )
    parser.add_argument(
        "--method", choices=("line", "dish", "checkerboard"), required=True,
        help="Calibration method."
    )
    parser.add_argument(
        "--out", required=True,
        help="Path for the output calibration JSON. Must not already exist."
    )
    parser.add_argument(
        "--diameter-mm", type=float,
        help="Known dish diameter in millimetres (for --method dish)."
    )
    parser.add_argument(
        "--grid", nargs=2, type=int, metavar=("COLS", "ROWS"),
        help="Checkerboard inner-corner counts (for --method checkerboard)."
    )
    parser.add_argument(
        "--square-mm", type=float,
        help="Known checkerboard square size in millimetres (for --method checkerboard)."
    )
    parser.add_argument(
        "--points", nargs="*", metavar="X,Y",
        help="Optional noninteractive control points. For line: sequential "
             "endpoint pairs. For dish: rim points. Use X,Y tokens or flattened "
             "X Y pairs."
    )
    parser.add_argument(
        "--length-mm", nargs="*", type=float, metavar="MM",
        help="Known line lengths in millimetres, one per line segment, for "
             "noninteractive --method line."
    )
    return parser


def calibrate(args):
    out_path = getattr(args, "out", None)
    if not out_path:
        raise ValueError(
            "Output path is required. Provide --out PATH. Existing files are "
            "never overwritten."
        )
    out_path = os.fspath(out_path)
    if os.path.exists(out_path):
        raise ValueError(
            f"Output file already exists: {out_path!r}. Choose a new --out path; "
            f"existing files are never overwritten."
        )
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.isdir(parent):
        raise ValueError(
            f"Output directory does not exist: {parent!r}. Create the directory "
            f"or choose a different --out path."
        )

    input_path = getattr(args, "input", None)
    if not input_path:
        raise ValueError("Input path is required. Provide --input PATH.")
    input_path = os.fspath(input_path)
    if not os.path.isfile(input_path):
        raise ValueError(f"Input file not found: {input_path!r}. Check --input PATH.")

    frame_idx = getattr(args, "frame", 0)
    if frame_idx is None:
        frame_idx = 0
    try:
        frame_idx = int(frame_idx)
    except Exception as exc:
        raise ValueError(
            f"Invalid --frame {frame_idx!r}: expected a zero-based non-negative "
            f"integer (images use frame 0)."
        ) from exc
    if frame_idx < 0:
        raise ValueError(
            f"Invalid --frame {frame_idx}: expected a zero-based non-negative "
            f"integer (images use frame 0)."
        )

    method = getattr(args, "method", None)
    if method not in ("line", "dish", "checkerboard"):
        raise ValueError("Invalid --method: expected 'line', 'dish', or 'checkerboard'.")

    image = _load_frame(input_path, frame_idx)
    h, w = image.shape[:2]

    if method == "line":
        points = _parse_points_arg(getattr(args, "points", None))
        lengths = getattr(args, "length_mm", None)

        if points is None:
            if lengths is not None:
                raise ValueError(
                    "--length-mm is only used with noninteractive --points for "
                    "line calibration. Omit it to use the interactive UI."
                )
            from calibration_web import collect_points
            points, lengths = collect_points(image, "line")
        if len(points) == 0:
            raise ValueError(
                "--points was provided but no coordinates were given. Omit "
                "--points to use the interactive UI, or provide X,Y values."
            )
        if len(points) < 2 or len(points) % 2 != 0:
            raise ValueError(
                "For --method line with --points, provide an even number of "
                "points (at least two points for one line segment), as X,Y "
                "tokens or flattened X Y pairs."
            )
        if lengths is None:
            raise ValueError(
                "For noninteractive --method line, --length-mm is required "
                "with one known length per line segment."
            )
        if len(lengths) != len(points) // 2:
            raise ValueError(
                f"Expected {len(points) // 2} value(s) in --length-mm for "
                f"{len(points) // 2} line segment(s), got {len(lengths)}. "
                f"Provide one positive length in millimetres per segment."
            )

        measurements = []
        for i in range(len(points) // 2):
            x1, y1 = points[2 * i]
            x2, y2 = points[2 * i + 1]
            _validate_point_in_image(
                f"line endpoint {2 * i + 1}", x1, y1, w, h
            )
            _validate_point_in_image(
                f"line endpoint {2 * i + 2}", x2, y2, w, h
            )
            length_mm = _ensure_positive_finite(
                f"--length-mm value {i + 1}", lengths[i]
            )
            px_len = math.hypot(x2 - x1, y2 - y1)
            if px_len <= 0:
                raise ValueError(
                    f"Line segment {i + 1} has zero pixel length. Choose two "
                    f"distinct endpoints."
                )
            measurements.append({
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "pixel_length": float(px_len),
                "length_mm": float(length_mm),
                "mm_per_px": float(length_mm / px_len)
            })

        mm_per_px, out_measurements, residual = _finalize_line_measurements(
            measurements
        )
        output = _make_output(
            method, frame_idx, mm_per_px, out_measurements, residual, w, h
        )

    elif method == "dish":
        points = _parse_points_arg(getattr(args, "points", None))
        diameter_mm_arg = getattr(args, "diameter_mm", None)
        if diameter_mm_arg is not None:
            diameter_mm_arg = _ensure_positive_finite(
                "--diameter-mm", diameter_mm_arg
            )

        if points is None:
            if diameter_mm_arg is None:
                raise ValueError("--method dish requires the known inner diameter via --diameter-mm.")
            from calibration_web import collect_points
            points, _ = collect_points(image, "dish", diameter_mm=diameter_mm_arg)
            diameter_mm = diameter_mm_arg
        else:
            if len(points) == 0:
                raise ValueError(
                    "--points was provided but no coordinates were given. Omit "
                    "--points to use the interactive UI, or provide X,Y values."
                )
            if diameter_mm_arg is None:
                raise ValueError(
                    "For noninteractive --method dish, --diameter-mm is required."
                )
            diameter_mm = diameter_mm_arg

        if len(points) < 3:
            raise ValueError(
                "Dish calibration requires at least three rim points. Provide "
                "them with --points or use the interactive UI."
            )
        for i, (x, y) in enumerate(points, start=1):
            _validate_point_in_image(f"rim point {i}", x, y, w, h)

        mm_per_px, measurements, residual = _finalize_dish(points, diameter_mm)
        output = _make_output(
            method, frame_idx, mm_per_px, measurements, residual, w, h
        )

    else:
        grid = getattr(args, "grid", None)
        if grid is None:
            raise ValueError(
                "For --method checkerboard, --grid COLS ROWS is required with "
                "inner-corner counts."
            )
        try:
            cols, rows = int(grid[0]), int(grid[1])
        except Exception as exc:
            raise ValueError(
                "Invalid --grid: expected two integers, COLS ROWS."
            ) from exc
        if cols < 2 or rows < 2:
            raise ValueError(
                "--grid COLS ROWS must each be at least 2 inner corners for "
                "adjacent-distance calibration."
            )
        if getattr(args, "square_mm", None) is None:
            raise ValueError(
                "For --method checkerboard, --square-mm is required."
            )
        square_mm = _ensure_positive_finite(
            "--square-mm", getattr(args, "square_mm")
        )
        mm_per_px, measurements, residual = _calibrate_checkerboard(
            image, cols, rows, square_mm
        )
        output = _make_output(
            method, frame_idx, mm_per_px, measurements, residual, w, h
        )

    _write_json_no_overwrite(out_path, output)
    try:
        from report_inputs import overlay_calibration, png
        image_path = Path(out_path).resolve().with_name(Path(out_path).stem + "_overlay.png")
        if not image_path.exists():
            png(image_path.parent, image_path, overlay_calibration(image, output))
    except Exception as error:
        warnings.warn(f"Calibration saved, but its report overlay failed: {error}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Calibrate flatworm top-view movies or images to "
                    "millimetres per pixel."
    )
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        calibrate(args)
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
