#!/usr/bin/env python3
"""Recalibrate binary classifier operating thresholds from scored labels.

This script only reads scores produced by fixed classifiers.  It does not train,
alter features, or change model weights.  It fits one threshold per classifier
by maximizing apparent balanced accuracy, breaking ties by the threshold
nearest to the original threshold.  It writes an opt-in sidecar JSON containing
new cutpoints and evaluation metrics.

Usage:
  python recalibrate.py --labels labels.csv --thresholds thresholds.json --out cutpoints.json
  python recalibrate.py --labels labels.csv --thresholds thresholds.json --out cutpoints.json --positive-label 1
  python recalibrate.py --labels labels.csv --thresholds thresholds.json --out cutpoints.json --positive-label clfA=malignant

labels.csv columns:
  classifier, score, label
  optional: group, direction
  - score must be numeric; missing/non-numeric/non-finite scores are excluded
    and counted, never coerced to zero.
  - label must be binary per classifier.
  - direction is 'ge' (score >= threshold predicts positive) or 'le'
    (score <= threshold predicts positive). Default is 'ge'.
  - group enables leave-one-group-out held-out evaluation when support is valid.

thresholds.json:
  Flat numeric mapping:
    {"clfA": 0.5, "clfB": 3.2}
  Or per-classifier objects:
    {"clfA": {"threshold": 0.5, "direction": "ge"}}
  Or nested:
    {"thresholds": {...}, "directions": {"clfA": "le"}}

Output JSON has top-level "cutpoints" (directly usable sidecar) and
"evaluation" (old/new apparent metrics, per-class counts, and grouped
held-out metrics/predictions when valid/honest; otherwise explicitly null).

No output file is overwritten.
"""

import argparse
import csv
import json
import math
import os
import sys

DIRECTIONS = ("ge", "le")
SCHEMA = "recalibrate.cutpoints.v1"


def fail(message, code=2):
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def normalize_direction(value, context):
    if value is None:
        return None
    if not isinstance(value, str):
        fail(f"{context}: direction must be 'ge' or 'le', got {value!r}")
    cleaned = value.strip().lower()
    if cleaned not in DIRECTIONS:
        fail(f"{context}: direction must be 'ge' or 'le', got {value!r}")
    return cleaned


def compare(score, threshold, direction):
    if direction == "ge":
        return score >= threshold
    if direction == "le":
        return score <= threshold
    fail(f"internal error: unknown direction {direction!r}")


def make_metrics(tp, tn, fp, fn, positive_label, negative_label, extra=None):
    pos_total = tp + fn
    neg_total = tn + fp
    n = tp + tn + fp + fn

    recall_pos = (tp / pos_total) if pos_total else None
    recall_neg = (tn / neg_total) if neg_total else None
    if recall_pos is not None and recall_neg is not None:
        balanced_accuracy = 0.5 * (recall_pos + recall_neg)
    else:
        balanced_accuracy = None

    accuracy = ((tp + tn) / n) if n else None
    precision_pos = (tp / (tp + fp)) if (tp + fp) else None
    precision_neg = (tn / (tn + fn)) if (tn + fn) else None

    per_class = {}
    for label, actual, predicted, correct in (
        (positive_label, pos_total, tp + fp, tp),
        (negative_label, neg_total, tn + fn, tn),
    ):
        per_class[label] = {
            "actual": actual,
            "predicted": predicted,
            "recall": (correct / actual) if actual else None,
            "precision": (correct / predicted) if predicted else None,
        }

    result = {
        "n": n,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "actual_counts": {
            positive_label: pos_total,
            negative_label: neg_total,
        },
        "predicted_counts": {
            positive_label: tp + fp,
            negative_label: tn + fn,
        },
        "confusion": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        },
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
        "recall": {
            positive_label: recall_pos,
            negative_label: recall_neg,
        },
        "precision": {
            positive_label: precision_pos,
            negative_label: precision_neg,
        },
        "per_class": per_class,
    }
    if extra:
        result.update(extra)
    return result


def metrics_from_threshold(data, threshold, direction, positive_label, negative_label, extra=None):
    tp = tn = fp = fn = 0
    for row in data:
        score = row["score"]
        label = row["label"]
        pred_pos = compare(score, threshold, direction)
        if label == positive_label:
            if pred_pos:
                tp += 1
            else:
                fn += 1
        elif label == negative_label:
            if pred_pos:
                fp += 1
            else:
                tn += 1
        else:
            fail(f"internal error: unexpected label {label!r}")

    result = make_metrics(tp, tn, fp, fn, positive_label, negative_label)
    result["threshold"] = threshold
    result["direction"] = direction
    if extra:
        result.update(extra)
    return result


def fit_threshold(data, direction, original_threshold, positive_label, negative_label):
    pos_total = 0
    score_counts = {}

    for row in data:
        score = row["score"]
        label = row["label"]
        counts = score_counts.get(score)
        if counts is None:
            counts = [0, 0]
            score_counts[score] = counts
        if label == positive_label:
            counts[0] += 1
            pos_total += 1
        elif label == negative_label:
            counts[1] += 1
        else:
            fail(f"internal error: unexpected label {label!r}")

    neg_total = len(data) - pos_total
    if pos_total == 0 or neg_total == 0:
        return None

    unique_scores = sorted(score_counts)
    candidates = []

    if direction == "ge":
        cum_pos = 0
        cum_neg = 0
        for score in unique_scores:
            p, n = score_counts[score]

            # threshold == score: predicts positive for scores >= score
            candidates.append((score, pos_total - cum_pos, neg_total - cum_neg))

            cum_pos += p
            cum_neg += n

            # threshold just above score: predicts positive for scores > score
            t_above = math.nextafter(score, math.inf)
            if math.isfinite(t_above):
                candidates.append((t_above, pos_total - cum_pos, neg_total - cum_neg))

    elif direction == "le":
        cum_pos = 0
        cum_neg = 0
        for score in unique_scores:
            p, n = score_counts[score]

            # threshold just below score: predicts positive for scores < score
            t_below = math.nextafter(score, -math.inf)
            if math.isfinite(t_below):
                candidates.append((t_below, cum_pos, cum_neg))

            # threshold == score: predicts positive for scores <= score
            cum_pos += p
            cum_neg += n
            candidates.append((score, cum_pos, cum_neg))

    else:
        fail(f"internal error: unknown direction {direction!r}")

    # Include the original threshold so "nearest original" can keep it.
    orig_pos = 0
    orig_neg = 0
    for row in data:
        if compare(row["score"], original_threshold, direction):
            if row["label"] == positive_label:
                orig_pos += 1
            elif row["label"] == negative_label:
                orig_neg += 1
    candidates.append((original_threshold, orig_pos, orig_neg))

    best_key = None
    best_threshold = None
    best_balanced_accuracy = None
    seen = set()

    for threshold, pred_pos, pred_neg in candidates:
        if not math.isfinite(threshold):
            continue
        if threshold in seen:
            continue
        seen.add(threshold)

        tpr = pred_pos / pos_total
        tnr = (neg_total - pred_neg) / neg_total
        balanced_accuracy = 0.5 * (tpr + tnr)

        # Deterministic tie preference: highest balanced accuracy, then nearest
        # original threshold, then smaller numeric threshold.
        key = (-balanced_accuracy, abs(threshold - original_threshold), threshold)
        if best_key is None or key < best_key:
            best_key = key
            best_threshold = threshold
            best_balanced_accuracy = balanced_accuracy

    if best_threshold is None:
        return None
    return best_threshold, best_balanced_accuracy


def infer_positive_label(classes):
    lower_to_original = {}
    for label in classes:
        lower_to_original[label.lower()] = label

    for token in ("1", "true", "yes", "pos", "positive", "y", "t"):
        if token in lower_to_original:
            return lower_to_original[token]

    return sorted(classes)[-1]


def build_grouped_heldout(data, has_group, direction, original_threshold,
                          positive_label, negative_label, classifier):
    if not has_group:
        return {
            "valid": False,
            "reason": "labels CSV has no group column",
            "n_groups": None,
            "folds": None,
            "aggregate": None,
            "predictions": None,
        }

    if any(row.get("group") is None for row in data):
        return {
            "valid": False,
            "reason": "some scorable rows have a missing group value",
            "n_groups": None,
            "folds": None,
            "aggregate": None,
            "predictions": None,
        }

    groups = sorted({row["group"] for row in data})
    if len(groups) < 2:
        return {
            "valid": False,
            "reason": "fewer than 2 groups are available for leave-one-group-out validation",
            "n_groups": len(groups),
            "folds": None,
            "aggregate": None,
            "predictions": None,
        }

    folds = []
    predictions = []
    total_tp = total_tn = total_fp = total_fn = 0

    for heldout_group in groups:
        train = [row for row in data if row["group"] != heldout_group]
        test = [row for row in data if row["group"] == heldout_group]

        train_labels = {row["label"] for row in train}
        if positive_label not in train_labels or negative_label not in train_labels:
            return {
                "valid": False,
                "reason": (
                    f"training fold for held-out group {heldout_group!r} "
                    "does not contain both classes"
                ),
                "n_groups": len(groups),
                "folds": None,
                "aggregate": None,
                "predictions": None,
            }

        fit_result = fit_threshold(
            train, direction, original_threshold, positive_label, negative_label
        )
        if fit_result is None:
            return {
                "valid": False,
                "reason": f"could not fit a threshold for held-out group {heldout_group!r}",
                "n_groups": len(groups),
                "folds": None,
                "aggregate": None,
                "predictions": None,
            }

        fold_threshold, _ = fit_result
        tp = tn = fp = fn = 0

        for row in test:
            pred_pos = compare(row["score"], fold_threshold, direction)
            pred_label = positive_label if pred_pos else negative_label

            predictions.append({
                "classifier": classifier,
                "row": row["row"],
                "group": heldout_group,
                "score": row["score"],
                "actual_label": row["label"],
                "predicted_label": pred_label,
                "fold_threshold": fold_threshold,
                "direction": direction,
            })

            if row["label"] == positive_label:
                if pred_pos:
                    tp += 1
                else:
                    fn += 1
            else:
                if pred_pos:
                    fp += 1
                else:
                    tn += 1

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

        fold_metrics = make_metrics(
            tp, tn, fp, fn, positive_label, negative_label,
            extra={
                "group": heldout_group,
                "n_train": len(train),
                "n_test": len(test),
                "threshold": fold_threshold,
                "direction": direction,
            },
        )
        folds.append({
            "group": heldout_group,
            "n_train": len(train),
            "n_test": len(test),
            "threshold": fold_threshold,
            "metrics": fold_metrics,
        })

    aggregate = make_metrics(
        total_tp, total_tn, total_fp, total_fn,
        positive_label, negative_label,
        extra={
            "n_folds": len(groups),
            "n_predictions": len(predictions),
        },
    )

    return {
        "valid": True,
        "reason": None,
        "n_groups": len(groups),
        "folds": folds,
        "aggregate": aggregate,
        "predictions": predictions,
    }


def load_thresholds(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            obj = json.load(handle)
    except FileNotFoundError:
        fail(f"thresholds JSON not found: {path}")
    except json.JSONDecodeError as exc:
        fail(f"could not parse thresholds JSON {path!r}: {exc}")
    except OSError as exc:
        fail(f"could not read thresholds JSON {path!r}: {exc}")

    if not isinstance(obj, dict):
        fail(f"thresholds JSON {path!r} must contain a JSON object")

    if isinstance(obj.get("thresholds"), dict):
        raw_map = obj["thresholds"]
        top_dirs = obj.get("directions", {})
    else:
        raw_map = dict(obj)
        top_dirs = {}
        if isinstance(raw_map.get("directions"), dict):
            top_dirs = raw_map.pop("directions")

    if not isinstance(raw_map, dict):
        fail(f"thresholds JSON {path!r} must map classifiers to thresholds")
    if not isinstance(top_dirs, dict):
        fail(f"thresholds JSON {path!r}: 'directions' must be an object")

    normalized_dirs = {}
    for classifier, direction in top_dirs.items():
        if not isinstance(classifier, str):
            fail(f"thresholds JSON {path!r}: direction keys must be classifier strings")
        normalized = normalize_direction(
            direction,
            f"thresholds JSON direction for classifier {classifier!r}",
        )
        if normalized is not None:
            normalized_dirs[classifier] = normalized

    return raw_map, normalized_dirs


def parse_threshold_entry(classifier, entry, top_dir, path):
    direction = None

    if isinstance(entry, dict):
        if "threshold" not in entry:
            fail(
                f"thresholds JSON {path!r}: entry for classifier {classifier!r} "
                "must contain 'threshold'"
            )
        value = entry["threshold"]
        if "direction" in entry:
            direction = normalize_direction(
                entry["direction"],
                f"thresholds JSON direction for classifier {classifier!r}",
            )
    else:
        value = entry

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(
            f"thresholds JSON {path!r}: threshold for classifier {classifier!r} "
            f"must be numeric, got {value!r}"
        )

    threshold = float(value)
    if not math.isfinite(threshold):
        fail(
            f"thresholds JSON {path!r}: threshold for classifier {classifier!r} "
            f"must be finite, got {value!r}"
        )

    if direction is not None and top_dir is not None and direction != top_dir:
        fail(
            f"thresholds JSON {path!r}: conflicting directions for classifier "
            f"{classifier!r}: entry says {direction!r}, top-level says {top_dir!r}"
        )

    return threshold, (direction if direction is not None else top_dir)


def read_labels(path):
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                fail(f"labels CSV {path!r} is empty or has no header row")

            required = ("classifier", "score", "label")
            missing = [name for name in required if name not in reader.fieldnames]
            if missing:
                fail(
                    f"labels CSV {path!r} is missing required column(s): "
                    f"{', '.join(missing)}"
                )

            has_group = "group" in reader.fieldnames
            has_direction = "direction" in reader.fieldnames
            classifier_rows = {}
            directions_by_classifier = {}

            for rownum, row in enumerate(reader, start=2):
                classifier_raw = row.get("classifier")
                classifier = classifier_raw.strip() if classifier_raw is not None else ""
                if not classifier:
                    fail(f"labels CSV {path!r} row {rownum}: empty classifier value")

                direction_raw = row.get("direction") if has_direction else None
                if direction_raw is not None:
                    direction_raw = direction_raw.strip()
                    if direction_raw:
                        direction = normalize_direction(
                            direction_raw,
                            f"labels CSV {path!r} row {rownum}",
                        )
                        directions_by_classifier.setdefault(classifier, set()).add(direction)

                classifier_rows.setdefault(classifier, []).append({
                    "row": rownum,
                    "score_raw": row.get("score"),
                    "label_raw": row.get("label"),
                    "group_raw": row.get("group") if has_group else None,
                })

            if not classifier_rows:
                fail(f"labels CSV {path!r} contains no data rows")

            return classifier_rows, directions_by_classifier, has_group

    except FileNotFoundError:
        fail(f"labels CSV not found: {path}")
    except csv.Error as exc:
        fail(f"could not parse labels CSV {path!r}: {exc}")
    except OSError as exc:
        fail(f"could not read labels CSV {path!r}: {exc}")


def parse_positive_label_args(items):
    global_label = None
    per_classifier = {}

    for item in items or []:
        if "=" in item:
            classifier, label = item.split("=", 1)
            classifier = classifier.strip()
            label = label.strip()
            if not classifier or not label:
                fail(
                    f"invalid --positive-label value {item!r}; "
                    "expected [CLASSIFIER=]LABEL"
                )
            if classifier in per_classifier and per_classifier[classifier] != label:
                fail(f"conflicting --positive-label values for classifier {classifier!r}")
            per_classifier[classifier] = label
        else:
            label = item.strip()
            if not label:
                fail("empty --positive-label value")
            if global_label is not None and global_label != label:
                fail(
                    "multiple global --positive-label values were given; "
                    "use CLASSIFIER=LABEL for per-classifier overrides"
                )
            global_label = label

    return global_label, per_classifier


def check_out_path(path):
    if os.path.exists(path):
        fail(f"output file already exists (refusing to overwrite): {path}")
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        fail(f"output directory does not exist: {parent}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Recalibrate binary classifier operating thresholds by maximizing "
            "balanced accuracy. Does not train or modify classifiers."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--labels",
        required=True,
        help="CSV with columns classifier,score,label and optional group,direction",
    )
    parser.add_argument(
        "--thresholds",
        required=True,
        help=(
            "JSON mapping classifier to original numeric threshold, or to "
            "{threshold: number, direction: 'ge'|'le'}"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output JSON path (must not already exist)",
    )
    parser.add_argument(
        "--positive-label",
        action="append",
        default=[],
        metavar="[CLASSIFIER=]LABEL",
        help="override inferred positive label; may be repeated",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    check_out_path(args.out)

    raw_thresholds, top_directions = load_thresholds(args.thresholds)
    classifier_rows, directions_by_classifier, has_group = read_labels(args.labels)
    global_positive_label, positive_by_classifier = parse_positive_label_args(
        args.positive_label
    )

    for classifier in positive_by_classifier:
        if classifier not in classifier_rows:
            fail(
                f"--positive-label was given for classifier {classifier!r}, "
                "but that classifier is not present in the labels CSV"
            )

    cutpoints = {}
    evaluation = {}
    warnings = []

    for classifier in sorted(classifier_rows):
        if classifier not in raw_thresholds:
            fail(f"thresholds JSON is missing classifier {classifier!r}")

        top_dir = top_directions.get(classifier)
        original_threshold, json_direction = parse_threshold_entry(
            classifier,
            raw_thresholds[classifier],
            top_dir,
            args.thresholds,
        )

        csv_dirs = directions_by_classifier.get(classifier, set())
        if len(csv_dirs) > 1:
            fail(
                f"classifier {classifier!r} has conflicting direction values "
                f"in labels CSV: {sorted(csv_dirs)}"
            )
        csv_direction = next(iter(csv_dirs)) if csv_dirs else None

        if (
            csv_direction is not None
            and json_direction is not None
            and csv_direction != json_direction
        ):
            fail(
                f"classifier {classifier!r} has conflicting directions: "
                f"labels CSV says {csv_direction!r}, thresholds JSON says {json_direction!r}"
            )

        direction = csv_direction or json_direction or "ge"

        data = []
        unscorable = {
            "missing_score": 0,
            "non_numeric_score": 0,
            "non_finite_score": 0,
            "missing_label": 0,
        }

        for raw in classifier_rows[classifier]:
            score_raw = raw["score_raw"]
            if score_raw is None or score_raw.strip() == "":
                unscorable["missing_score"] += 1
                continue

            try:
                score = float(score_raw)
            except ValueError:
                unscorable["non_numeric_score"] += 1
                continue

            if not math.isfinite(score):
                unscorable["non_finite_score"] += 1
                continue

            label_raw = raw["label_raw"]
            label = label_raw.strip() if label_raw is not None else ""
            if not label:
                unscorable["missing_label"] += 1
                continue

            group = None
            if has_group:
                group_raw = raw["group_raw"]
                group = group_raw.strip() if group_raw is not None else ""
                if group == "":
                    group = None

            data.append({
                "row": raw["row"],
                "score": score,
                "label": label,
                "group": group,
            })

        if not data:
            fail(f"classifier {classifier!r} has no scorable rows")

        classes = sorted({row["label"] for row in data})
        if len(classes) != 2:
            fail(
                f"classifier {classifier!r} must have exactly two labels among "
                f"scorable rows; found {classes}"
            )

        if classifier in positive_by_classifier:
            positive_label = positive_by_classifier[classifier]
        elif global_positive_label is not None:
            positive_label = global_positive_label
        else:
            positive_label = infer_positive_label(classes)

        if positive_label not in classes:
            fail(
                f"positive label {positive_label!r} for classifier {classifier!r} "
                f"is not one of the scorable labels {classes}"
            )

        negative_label = classes[1] if positive_label == classes[0] else classes[0]

        fit_result = fit_threshold(
            data,
            direction,
            original_threshold,
            positive_label,
            negative_label,
        )
        if fit_result is None:
            fail(f"could not fit a threshold for classifier {classifier!r}")

        new_threshold, _ = fit_result

        apparent_extra = {
            "total_rows": len(classifier_rows[classifier]),
            "scored_rows": len(data),
            "unscorable": unscorable,
        }
        old_metrics = metrics_from_threshold(
            data,
            original_threshold,
            direction,
            positive_label,
            negative_label,
            extra=apparent_extra,
        )
        new_metrics = metrics_from_threshold(
            data,
            new_threshold,
            direction,
            positive_label,
            negative_label,
            extra=apparent_extra,
        )

        grouped_heldout = build_grouped_heldout(
            data,
            has_group,
            direction,
            original_threshold,
            positive_label,
            negative_label,
            classifier,
        )

        cutpoints[classifier] = {
            "threshold": new_threshold,
            "direction": direction,
            "positive_label": positive_label,
            "negative_label": negative_label,
        }
        evaluation[classifier] = {
            "original_threshold": original_threshold,
            "apparent_old": old_metrics,
            "apparent_new": new_metrics,
            "grouped_heldout": grouped_heldout,
        }

    extra_thresholds = sorted(set(raw_thresholds) - set(classifier_rows))
    if extra_thresholds:
        warnings.append(
            "thresholds JSON contains classifiers not present in labels CSV: "
            f"{extra_thresholds}"
        )

    result = {
        "schema": SCHEMA,
        "generated_by": "recalibrate.py",
        "labels_file": args.labels,
        "thresholds_file": args.thresholds,
        "cutpoints": cutpoints,
        "evaluation": evaluation,
        "warnings": warnings,
    }

    try:
        with open(args.out, "x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError:
        fail(f"output file already exists (refusing to overwrite): {args.out}")
    except OSError as exc:
        fail(f"could not write output file {args.out!r}: {exc}")


if __name__ == "__main__":
    main()
