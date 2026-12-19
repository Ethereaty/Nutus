"""Deterministic opt-in recording Q80 background on a verifiable native clock."""
from fractions import Fraction
from hashlib import sha256
import numpy as np
import av

def recording_q80(source):
    """Measure q80 from seven exact native frames chosen from this recording.

    Suitable only where the animal does not remain over the same pixels. This
    never interpolates video frames, imports older results, or reuses another
    recording's background. Missed/incorrect PTS or invalid input aborts.
    """
    if not source.legacy or source.fps != Fraction(30000,1001) or source.time_base != Fraction(1,30000):
        raise ValueError("recording-q80 requires the native 29.970 fps / 1/30000 HEVC clock; use an aligned wet blank otherwise.")
    from media import to_y10
    frames=[];indices=[]
    with av.open(str(source.path),hwaccel=source.hardware_acceleration()) as c:
        stream=c.streams.video[0]; n=int(stream.frames or 0)
        if n<14:
            raise ValueError("recording-q80 needs a recorded native frame count of at least 14.")
        indices=[round(Fraction(n-1)*(Fraction(3,100)+Fraction(94,100)*k/6)) for k in range(7)]
        if len(set(indices))!=7:
            raise ValueError("recording-q80 sample indices were duplicated.")
        for index in indices:
            target=index*1001
            c.seek(target,stream=stream,any_frame=False,backward=True)
            for frame in c.decode(stream):
                if frame.pts is None:
                    raise ValueError("Missing native PTS during recording-q80 background extraction.")
                if frame.pts<target:continue
                if frame.pts!=target or frame.time_base!=source.time_base:
                    raise ValueError(f"Could not recover exact native background PTS {target}.")
                frames.append(to_y10(frame).copy())
                break
            else:
                raise ValueError(f"Recording ended before background PTS {target}.")
    image=np.empty((source.height,source.width),np.uint16)
    for lo in range(0,image.shape[0],64):
        hi=lo+64
        image[lo:hi]=np.rint(np.percentile(np.stack([frame[lo:hi] for frame in frames]),80,axis=0)).astype(np.uint16)
    return image,dict(quantile_percent=80,frame_indices=indices,pts=[i*1001 for i in indices],
        native_frame_count=n,native_luma_sha256=sha256(image.tobytes(order='C')).hexdigest(),
        selection="seven exact equally-spaced native frames between 3 and 97 percent of frame range",
        limitation="stationary animals may be absorbed into a recording-derived background")
