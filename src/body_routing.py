"""Decide body-size routing from temporally qualified native-frame masks."""
from statistics import median

MIN_OBSERVATIONS = 30
REFERENCE_LENGTH_PX = 295.5
START_RUN = 5
RELATIVE_AGREEMENT = .20


def scale_factor(length):
    ratio = length / REFERENCE_LENGTH_PX
    return 1.0 if .8 <= ratio <= 1.25 else ratio


class BodyRouting:
    def __init__(self, full_min, manual_length=None):
        self.cutoff = full_min
        self.manual = manual_length is not None
        self.length = manual_length
        self.mode = "centroid" if self.manual and manual_length < full_min else "full"
        self.factor = manual_length/REFERENCE_LENGTH_PX if self.manual else 1.
        self.start_s = None
        self.observations = 0
        self.decision = None
        self._run = []
        self._lengths = []

    def observe(self, row, next_frame, next_seconds, qualified):
        if self.manual or self.decision is not None:
            return False
        if not qualified:
            if self.start_s is None:
                self._run.clear()
            return False
        length = float(row["major"])
        if self.start_s is None:
            self._run.append((float(row["time_s"]), length))
            if len(self._run) < START_RUN:
                return False
            self.start_s = self._run[0][0]
            self._lengths = [value for _, value in self._run]
        else:
            self._lengths.append(length)
        self.observations = len(self._lengths)
        if self.observations < MIN_OBSERVATIONS:
            return False
        midpoint = self.observations // 2
        first, second = median(self._lengths[:midpoint]), median(self._lengths[midpoint:])
        length = median(self._lengths)
        stable = abs(first-second) <= RELATIVE_AGREEMENT*max(first,second)
        if not stable or (min(first,second) < self.cutoff <= max(first,second)):
            return False
        self.length = length
        self.factor = scale_factor(length)
        self.mode = "centroid" if max(first,second) < self.cutoff else "full"
        self.decision = dict(frame=next_frame, time_s=next_seconds,
                             first_stable_s=self.start_s, observations=self.observations,
                             median_major_px=length, half_medians_px=[first,second],
                             body_threshold_px=self.cutoff, scale_factor=self.factor,
                             nominal_60s_elapsed=next_seconds-self.start_s>60,
                             mode=self.mode, evidence="native_mask_major_with_temporal_quality")
        return True

    def evidence(self):
        return {"length_px":self.length, "observations":self.observations,
                "first_stable_s":self.start_s, "source":"manual_mm" if self.manual else "native_masks",
                "status":"decided" if self.manual or self.decision else "body_size_pending",
                "decision":self.decision}
