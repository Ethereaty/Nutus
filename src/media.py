from __future__ import annotations

import math

import hashlib
import re
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import av
except ImportError:  # pragma: no cover
    av = None


IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".pnm",
    ".ppm",
    ".pgm",
    ".pbm",
}


def _natural_key_from_str(value: str):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in re.split(r"(\d+)", value)
        if part != ""
    )


def _natural_key_path(path: Path):
    return _natural_key_from_str(path.name), path.name


def _list_sequence_files(folder: Path) -> List[Path]:
    folder = Path(folder)
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    files.sort(key=_natural_key_path)
    return files


def _as_fraction(value, name: str) -> Fraction:
    if isinstance(value, Fraction):
        out = value
    elif isinstance(value, int):
        out = Fraction(value, 1)
    elif isinstance(value, float):
        out = Fraction(str(value)).limit_denominator(1_000_000)
    else:
        try:
            out = Fraction(value)
        except Exception as exc:
            raise ValueError(f"{name} must be a positive number or Fraction") from exc
    if out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def _sequence_error(path: Path, message: str) -> ValueError:
    suffixes = ", ".join(sorted(IMAGE_SUFFIXES))
    return ValueError(
        f"{message}\n"
        f"Image sequence folder: {path}\n"
        f"Supported image suffixes: {suffixes}\n"
        f"Pass sequence_fps explicitly, for example: "
        f"VideoSource({str(path)!r}, sequence_fps=29.97)\n"
        f"Or convert the sequence to a video with ffmpeg:\n"
        f"  ffmpeg -framerate 29.97 -i {str(path / '%06d.png')!r} "
        f"-c:v libx264 -pix_fmt yuv420p out.mp4"
    )


def _frame_format_name(frame) -> str:
    fmt = getattr(frame, "format", None)
    name = getattr(fmt, "name", None)
    if name:
        return str(name)
    return str(fmt)


def _format_bits(fmt_name: str) -> int:
    if not fmt_name:
        return 8
    lower = fmt_name.lower()
    if lower in {"nv12","nv21"}:
        return 8
    if "16" in lower:
        return 16
    if "12" in lower:
        return 12
    if "10" in lower:
        return 10
    return 8


def _is_8bit_yuv_or_gray(fmt_name: str) -> bool:
    if not fmt_name:
        return False
    lower = fmt_name.lower()
    if lower in {"gray", "gray8"}:
        return True
    if lower.startswith("nv12") or lower.startswith("nv21"):
        return True
    if lower.startswith("yuvj") or lower.startswith("yuv"):
        if any(token in lower for token in ("10", "12", "16", "p010", "p016")):
            return False
        return True
    return False


def _plane_array(plane, dtype):
    try:
        buf = memoryview(plane)
    except TypeError:
        buf = bytes(plane)
    return np.frombuffer(buf, dtype=dtype)


def _scale_y8_to_y10(y8: np.ndarray, full_range: bool = False) -> np.ndarray:
    y8 = np.asarray(y8)
    if y8.dtype != np.uint8:
        y8 = np.clip(y8, 0, 255).astype(np.uint8)
    y32 = y8.astype(np.uint32)
    if full_range:
        y32 = (y32 * 1023 + 127) // 255
    else:
        y32 = y32 << 2
    return np.ascontiguousarray(y32, dtype=np.uint16)


def to_y10(frame, legacy_y=None):
    """
    Return a contiguous uint16 Y plane in 10-bit intensity units.

    For 8-bit YUV/gray frames this maps limited-range Y by << 2 and full-range
    Y by 0..255 -> 0..1023.  For >8-bit frames the frame is reformatted to
    yuv420p10le so higher bit depths are handled safely by PyAV.
    """
    if isinstance(frame, np.ndarray):
        if frame.ndim == 2:
            return _scale_y8_to_y10(frame, full_range=False)
        if frame.ndim == 3 and frame.shape[2] == 3:
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            return _scale_y8_to_y10(yuv[:, :, 0], full_range=True)
        raise ValueError("to_y10 ndarray input must be 2-D grayscale or 3-D BGR")

    fmt_name = _frame_format_name(frame)
    bits = _format_bits(fmt_name)
    if fmt_name=='p010le':
        plane=frame.planes[0]
        buf=_plane_array(plane,np.dtype('<u2')).reshape(frame.height,plane.line_size//2)
        return np.right_shift(buf[:,:frame.width],6)

    if legacy_y is None and bits >= 10:
        try:
            from .tracking import read_native_y as legacy_y
        except Exception:
            legacy_y = None

    if legacy_y is not None and bits >= 10:
        try:
            y = legacy_y(frame)
            arr = np.asarray(y)
            if arr.size:
                if arr.ndim == 2:
                    if arr.shape[0] >= frame.height and arr.shape[1] >= frame.width:
                        arr = arr[: frame.height, : frame.width]
                    if arr.dtype != np.uint16:
                        arr = arr.astype(np.uint16)
                    return np.ascontiguousarray(arr, dtype=np.uint16)
        except Exception:
            pass

    if _is_8bit_yuv_or_gray(fmt_name):
        plane = frame.planes[0]
        arr = _plane_array(plane, np.uint8)
        arr = arr.reshape(frame.height, plane.line_size)[:, : frame.width]
        full_range = fmt_name.lower().startswith("yuvj")
        color_range = getattr(frame, "color_range", None)
        if color_range is not None:
            try:
                if int(color_range) == 2:
                    full_range = True
            except Exception:
                full_range = full_range or str(color_range).lower() in {
                    "2",
                    "full",
                    "jpeg",
                }
        return _scale_y8_to_y10(arr, full_range=full_range)

    if fmt_name != "yuv420p10le":
        try:
            frame = frame.reformat(format="yuv420p10le")
        except Exception as exc:
            raise ValueError(
                f"Unsupported frame format {fmt_name!r}; "
                f"could not reformat to yuv420p10le"
            ) from exc

    plane = frame.planes[0]
    if plane.line_size % 2 != 0:
        raise ValueError("Invalid yuv420p10le Y-plane line size")
    line_u16 = plane.line_size // 2
    arr = _plane_array(plane, np.dtype("<u2"))
    arr = arr.reshape(frame.height, line_u16)[:, : frame.width]
    return np.ascontiguousarray(arr, dtype=np.uint16)


def to_bgr(frame):
    """Return a contiguous uint8 BGR ndarray from a PyAV VideoFrame/ndarray."""
    if isinstance(frame, np.ndarray):
        if frame.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        return np.ascontiguousarray(frame)

    try:
        arr = frame.to_ndarray(format="bgr24")
    except Exception:
        try:
            frame = frame.reformat(format="bgr24")
            arr = frame.to_ndarray(format="bgr24")
        except Exception as exc:
            raise ValueError("Could not convert video frame to BGR24") from exc
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _codec_bits(codec_context) -> int:
    bits = getattr(codec_context, "bits_per_raw_sample", None)
    if bits:
        try:
            bits = int(bits)
            if bits > 0:
                return bits
        except Exception:
            pass

    for attr in ("format", "pix_fmt"):
        value = getattr(codec_context, attr, None)
        if value is None:
            continue
        name = getattr(value, "name", None) or str(value)
        bits = _format_bits(name)
        if bits > 8:
            return bits
    return 8


class VideoSource:
    def __init__(self, path, sequence_fps=None, videotoolbox=False):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Path does not exist: {self.path}")

        self._is_sequence = self.path.is_dir()
        self.videotoolbox = bool(videotoolbox)
        if self.videotoolbox and self._is_sequence:
            raise ValueError('VideoToolbox is not available for image sequences.')
        self._frame_paths: Optional[List[Path]] = None
        self._sequence_fps: Optional[Fraction] = None
        self._first_pts: Optional[int] = None
        self._legacy = False

        if self._is_sequence:
            if sequence_fps is None:
                raise _sequence_error(
                    self.path,
                    "sequence_fps is required for an image-sequence directory; "
                    "there is no default nominal frame rate.",
                )
            self._sequence_fps = _as_fraction(sequence_fps, "sequence_fps")
            self._frame_paths = _list_sequence_files(self.path)
            if not self._frame_paths:
                raise _sequence_error(
                    self.path,
                    "No supported image files were found in the sequence folder.",
                )

            first = cv2.imread(str(self._frame_paths[0]), cv2.IMREAD_COLOR)
            if first is None:
                raise _sequence_error(
                    self.path,
                    f"OpenCV could not read the first image: {self._frame_paths[0]}",
                )
            self._height, self._width = int(first.shape[0]), int(first.shape[1])
            self._fps = self._sequence_fps
            self._time_base = Fraction(1, 1) / self._sequence_fps
            self._codec = "image_sequence"
            self._legacy = False
        else:
            if sequence_fps is not None:
                raise ValueError(
                    "sequence_fps is only valid when the path is an image-sequence "
                    "directory"
                )
            if av is None:
                raise ImportError("PyAV is required to open video files")
            self._init_video()

    def hardware_acceleration(self):
        return av.codec.hwaccel.HWAccel('videotoolbox',allow_software_fallback=False) if self.videotoolbox else None

    def _init_video(self):
        with av.open(str(self.path),hwaccel=self.hardware_acceleration()) as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if len(video_streams) != 1:
                raise ValueError(
                    f"Expected exactly one video stream, found {len(video_streams)} "
                    f"in {self.path}"
                )
            stream = video_streams[0]
            codec_context = stream.codec_context

            if stream.time_base is None:
                raise ValueError(
                    f"Video stream in {self.path} has no time_base; cannot decode "
                    f"exact timestamps"
                )

            self._width = int(codec_context.width)
            self._height = int(codec_context.height)
            self._codec = str(codec_context.name)
            self._time_base = Fraction(stream.time_base)
            if self._time_base <= 0:
                raise ValueError(f"Invalid time_base in {self.path}")

            rate = stream.average_rate
            if rate is not None:
                try:
                    rate_frac = Fraction(rate)
                    if rate_frac > 0:
                        self._fps = rate_frac
                    else:
                        self._fps = None
                except Exception:
                    self._fps = None
            else:
                self._fps = None

            stream.thread_count = 2
            first = next(container.decode(stream), None)
            if first is None or first.pts is None:
                raise ValueError("Video needs a decodable first frame with PTS; re-encode with ffmpeg -i input.mov -c:v libx264 output.mp4.")
            first_pts = self._first_pts = int(first.pts)
            bits = max(_codec_bits(codec_context),_format_bits(_frame_format_name(first)))
            self._legacy = bool(
                self._codec in {"hevc", "h265"}
                and bits == 10
                and self._time_base == Fraction(1, 30000)
                and first_pts == 0
                and self._fps == Fraction(30000, 1001)
            )

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def legacy(self) -> bool:
        return self._legacy

    @property
    def time_base(self) -> Fraction:
        return self._time_base

    @property
    def fps(self) -> Optional[Fraction]:
        return self._fps

    @property
    def codec(self) -> str:
        return self._codec

    def iter_frames(self) -> Iterator[Tuple[int, int, float, object]]:
        if self._is_sequence:
            assert self._frame_paths is not None
            assert self._sequence_fps is not None
            expected_shape = (self._height, self._width)
            for dense, image_path in enumerate(self._frame_paths):
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise _sequence_error(
                        self.path,
                        f"OpenCV could not read image file: {image_path}",
                    )
                if image.shape[:2] != expected_shape:
                    raise _sequence_error(
                        self.path,
                        f"Image dimensions changed at {image_path}: expected "
                        f"{self._width}x{self._height}, got "
                        f"{image.shape[1]}x{image.shape[0]}",
                    )
                pts = dense
                seconds = float(Fraction(dense, 1) / self._sequence_fps)
                yield dense, pts, seconds, image
            return

        with av.open(str(self.path), hwaccel=self.hardware_acceleration()) as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if len(video_streams) != 1:
                raise ValueError(
                    f"Expected exactly one video stream, found {len(video_streams)} "
                    f"in {self.path}"
                )
            stream = video_streams[0]
            time_base = Fraction(stream.time_base)
            stream.thread_count = 4
            first_time = previous = None
            for dense, frame in enumerate(container.decode(stream)):
                if self.videotoolbox and not stream.codec_context.is_hwaccel:
                    raise ValueError("VideoToolbox requested but not active in the tracking decoder.")
                if frame.pts is None:
                    raise ValueError("Video frame has no PTS. Re-encode with ffmpeg -i input.mov -c:v libx264 output.mp4.")
                if (frame.width,frame.height) != (self.width,self.height):
                    raise ValueError("Video dimensions change within the stream. Re-encode to a fixed frame size.")
                timestamp = frame.pts * Fraction(frame.time_base or time_base)
                if previous is not None and timestamp <= previous:
                    raise ValueError("Video timestamps repeat or reverse. Re-encode with monotonically increasing PTS.")
                previous = timestamp
                if first_time is None:
                    first_time = timestamp
                tick = timestamp/time_base
                if tick.denominator != 1:
                    raise ValueError("Frame timestamp cannot be represented in the declared stream time base.")
                yield dense,int(tick),float(timestamp-first_time),frame


def _nearest_index(times: Sequence, target, lo: int, hi: int) -> int:
    if hi < lo:
        raise ValueError("Invalid nearest-index search range")
    pos = bisect_left(times, target, lo, hi + 1)
    if pos <= lo:
        return lo
    if pos > hi:
        return hi
    before = pos - 1
    if abs(times[pos] - target) < abs(times[before] - target):
        return pos
    return before


def sample_clock(
    times: Sequence,
    start: int,
    duration: float = 2.97,
    count: int = 15,
    legacy: bool = False,
) -> Tuple[int, List[int]]:
    """
    Return (exclusive_end_index, sample_indices).

    The window starts at `start` and covers `duration` seconds of frame
    timestamps.  Sample targets are chosen by timestamp and snapped to the
    nearest frame index.  Indices are required to be strictly increasing and
    unique; short windows are rejected.
    """
    if count < 2:
        raise ValueError("count must be at least 2")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive")
    if start < 0 or start >= len(times):
        raise ValueError("start index is out of range")
    if len(times) < 2:
        raise ValueError("short window: need at least two timestamps")

    if not all(math.isfinite(t) for t in times):
        raise ValueError("Frame timestamps must be finite.")
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            raise ValueError(
                "timestamps must be strictly increasing for sample_clock"
            )

    if legacy:
        diffs = [float(times[i + 1] - times[i]) for i in range(len(times) - 1)]
        if not diffs:
            raise ValueError("short window: no frame intervals")
        diffs_sorted = sorted(diffs)
        median_dt = diffs_sorted[len(diffs_sorted) // 2]
        if median_dt <= 0:
            raise ValueError("invalid timestamps")
        fps = 1.0 / median_dt
        n_frames = int(round(duration * fps))
        if n_frames < count:
            raise ValueError(
                f"short window: legacy window covers {n_frames} frames, "
                f"but count={count}"
            )
        end = start + n_frames
        if end > len(times):
            raise ValueError(
                f"short window: need index {end} but only {len(times)} timestamps "
                f"are available"
            )
        last = end - 1
        indices = [start + round(i*(last-start)/(count-1)) for i in range(count)]
        for i in range(1, len(indices)):
            if indices[i] <= indices[i - 1]:
                raise ValueError(
                    "sample_clock produced duplicate or non-monotonic indices"
                )
        return end, indices

    start_time = times[start]
    end_time = start_time + duration
    if end_time > times[-1] + (times[-1] - times[-2]) + 1e-9:
        raise ValueError("Recording ends before the window is complete. Use an earlier --first or a shorter --window-seconds.")
    end = bisect_left(times, end_time, start, len(times))
    if end <= start:
        raise ValueError("short window: no frames in requested duration")
    if end - start < count:
        raise ValueError(
            f"short window: {end - start} frames in window, but count={count}"
        )

    last = end - 1
    span = times[last] - times[start]
    if span <= 0:
        raise ValueError("short window: zero timestamp span")

    targets = [times[start] + span * i / (count - 1) for i in range(count)]
    indices = [_nearest_index(times, t, start, last) for t in targets]
    for i in range(1, len(indices)):
        if indices[i] <= indices[i - 1]:
            raise ValueError(
                "sample_clock produced duplicate or non-monotonic indices"
            )
    return end, indices


def fingerprint(path) -> str:
    """
    sha256 for a file.

    For a folder, hash supported image files after natural sorting, including
    each stable relative filename and its content.
    """
    p = Path(path)
    if p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    if p.is_dir():
        files = _list_sequence_files(p)
        if not files:
            raise _sequence_error(
                p,
                "No supported image files were found for fingerprinting.",
            )
        h = hashlib.sha256()
        for file_path in files:
            rel = file_path.relative_to(p).as_posix()
            rel_bytes = rel.encode("utf-8")
            h.update(len(rel_bytes).to_bytes(8, "big"))
            h.update(rel_bytes)
            with open(file_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            h.update(b"\0")
        return h.hexdigest()

    raise FileNotFoundError(f"Path does not exist: {p}")


def selected_frames(source, indices, *, legacy=False, sequence_fps=None):
    """Yield only requested frames, retaining the original HEVC seek convention."""
    needed = set(indices)
    if not needed:
        return
    last = max(needed)
    if legacy:
        with av.open(str(source)) as movie:
            stream = movie.streams.video[0]
            if stream.time_base != Fraction(1, 30000):
                raise ValueError("Reference tracking requires the original 1/30000 time base.")
            stream.thread_count = 4
            stream.thread_type = "AUTO"
            movie.seek(min(needed)*1001, stream=stream)
            for frame in movie.decode(stream):
                if frame.pts is None:
                    continue
                index, remainder = divmod(frame.pts, 1001)
                if index > last:
                    break
                if not remainder and index in needed:
                    needed.remove(index)
                    yield index, frame
                    if not needed:
                        return
    else:
        for index, _, _, frame in VideoSource(source, sequence_fps).iter_frames():
            if index in needed:
                needed.remove(index)
                yield index, frame
            if index >= last:
                break
    if needed:
        raise ValueError(f"Missing requested source frames: {sorted(needed)}")


def gray_pixels(frame):
    """Maintain distinct image-sequence and video conversions for frame differences."""
    if isinstance(frame, np.ndarray):
        return cv2.cvtColor(to_bgr(frame), cv2.COLOR_BGR2GRAY)
    return frame.to_ndarray(format="gray")
