"""Apply optional user-fitted cutpoints to scores without changing features."""
import json
import math


def apply_cuts(result, path):
    cuts = json.loads(path.read_text(encoding="utf-8"))["cutpoints"]
    scores = {}
    for name, entry in result.get("local_activity_model",{}).items():
        scores[f"local_activity.{name}"] = entry.get("score")
    for name, entry in result.get("curl_comparison_models",{}).items():
        if isinstance(entry,list) and entry:
            scores[f"curl.{name}"] = entry[0]
    scores["curl.rule"] = result.get("curl_rule",{}).get("score")
    for name, entry in result.get("other_postures",{}).items():
        scores[name] = entry.get("probability")
    answer = {}
    for name, cut in cuts.items():
        if name not in scores:
            if name not in {"curl.motion_and_contour","curl.motion_contour_and_shape"}:
                raise ValueError(f"Unknown or unscored classifier {name!r}; see recalibrate.py --help and README.")
        score = scores.get(name)
        direction = cut["direction"]
        threshold = float(cut["threshold"])
        if direction not in ("ge","le") or not math.isfinite(threshold):
            raise ValueError(f"Invalid cutoff for {name}; use a finite threshold and direction ge or le.")
        positive = None if score is None or not math.isfinite(score) else (
            score >= threshold if direction=="ge" else score <= threshold)
        answer[name] = None if positive is None else cut["positive_label" if positive else "negative_label"]
    return answer
