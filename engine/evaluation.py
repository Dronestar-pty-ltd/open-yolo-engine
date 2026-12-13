# SPDX-License-Identifier: AGPL-3.0-only
"""Confidence-ranked and operating-point object detection metrics."""
from bisect import bisect_left, bisect_right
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


def calculate(truth, detections, classes, confidence, threshold, *, confidence_thresholds=(), class_filter=None):
    by_class = defaultdict(list)
    for score, image, cls, box in detections:
        by_class[cls].append((score, image, box))
    per_class = []
    thresholds = sorted(set([confidence, *confidence_thresholds]))
    threshold_totals = {value: [0, 0, 0] for value in thresholds}
    for cls, name in enumerate(classes):
        if class_filter is not None and cls not in class_filter:
            continue
        targets = truth.get(cls, {})
        positives = sum(map(len, targets.values()))
        ranked = sorted(by_class[cls], key=lambda row: -row[0])
        # Every confidence cutoff selects a prefix of the same greedy match sequence.
        matched = list(ranked_matches(ranked, targets, threshold))
        scores = [-row[0] for row in ranked]
        cumulative = [0]
        for match in matched:
            cumulative.append(cumulative[-1] + match)
        for value in thresholds:
            count = bisect_right(scores, -value)
            true = cumulative[count]
            totals = threshold_totals[value]
            totals[0] += true
            totals[1] += count - true
            totals[2] += positives - true
        count = bisect_right(scores, -confidence)
        tp = cumulative[count]
        ap = [average_precision(ranked_matches(ranked, targets, i / 100), positives)
              for i in range(50, 100, 5)] if positives else []
        per_class.append({"class_id": cls, "class_name": name, "annotations": positives,
                          "ap50": ap[0] if ap else None, "ap50_95": sum(ap)/len(ap) if ap else None,
                          **operating_point(tp, count - tp, positives - tp)})
    covered = [row for row in per_class if row["annotations"]]
    return {**operating_point(*threshold_totals[confidence]), "per_class": per_class,
            "confidence_analysis": [{"confidence": value, **operating_point(*threshold_totals[value])}
                                    for value in sorted(confidence_thresholds)],
            "map50": sum(r["ap50"] for r in covered)/len(covered) if covered else None,
            "map50_95": sum(r["ap50_95"] for r in covered)/len(covered) if covered else None}
