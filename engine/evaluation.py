# SPDX-License-Identifier: AGPL-3.0-only
"""Confidence-ranked and operating-point object detection metrics."""
from bisect import bisect_left
from collections import defaultdict


def box_iou(a, b):
    width = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    height = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    intersection = width * height
    union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
    return intersection / union if union > 0 else 0


def ranked_matches(detections, truth, threshold):
    matched = defaultdict(set)
    for _, image, box in detections:
        candidates = ((box_iou(box, target), i) for i, target in enumerate(truth.get(image, ()))
                      if i not in matched[image])
        iou, index = max(candidates, default=(-1, -1))
        if iou >= threshold:
            matched[image].add(index)
            yield True
        else:
            yield False


def average_precision(matches, positives):
    if not positives:
        return None
    recall, precision = [], []
    true = 0
    for rank, match in enumerate(matches, 1):
        true += match
        recall.append(true / positives)
        precision.append(true / rank)
    best = 0
    for index in reversed(range(len(precision))):
        best = max(best, precision[index])
        precision[index] = best
    indices = [bisect_left(recall, point / 100) for point in range(101)]
    return sum(precision[i] for i in indices if i < len(precision)) / 101


def operating_point(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def calculate(truth, detections, classes, confidence, threshold):
    by_class = defaultdict(list)
    for score, image, cls, box in detections:
        by_class[cls].append((score, image, box))
    per_class = []
    for cls, name in enumerate(classes):
        targets = truth.get(cls, {})
        positives = sum(map(len, targets.values()))
        ranked = sorted(by_class[cls], key=lambda row: -row[0])
        selected = [row for row in ranked if row[0] >= confidence]
        tp = sum(ranked_matches(selected, targets, threshold))
        ap = [average_precision(ranked_matches(ranked, targets, i / 100), positives)
              for i in range(50, 100, 5)] if positives else []
        per_class.append({"class_id": cls, "class_name": name, "annotations": positives,
                          "ap50": ap[0] if ap else None, "ap50_95": sum(ap)/len(ap) if ap else None,
                          **operating_point(tp, len(selected) - tp, positives - tp)})
    covered = [row for row in per_class if row["annotations"]]
    totals = [sum(row[key] for row in per_class) for key in ("true_positives", "false_positives", "false_negatives")]
    return {**operating_point(*totals), "per_class": per_class,
            "map50": sum(r["ap50"] for r in covered)/len(covered) if covered else None,
            "map50_95": sum(r["ap50_95"] for r in covered)/len(covered) if covered else None}
