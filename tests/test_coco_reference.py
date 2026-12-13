# SPDX-License-Identifier: AGPL-3.0-only
"""Optional comparison of the supported metric scope with COCOeval."""
import pytest

from engine.evaluation import calculate

pytest.importorskip("pycocotools")
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def box(x, y=0):
    return {"x": x, "y": y, "width": 40, "height": 40}


@pytest.mark.parametrize("predictions", [
    [(0.95, 1, 0, box(0)), (0.90, 1, 0, box(28)), (0.80, 1, 1, box(0))],
    [(0.95, 1, 0, box(0)), (0.91, 2, 0, box(20)), (0.90, 1, 0, box(0)),
     (0.85, 1, 0, box(27)), (0.85, 1, 1, box(4)), (0.70, 2, 2, box(0))],
    [(0.9, 2, 2, box(0))],
])
def test_ranked_ap_against_coco(predictions):
    classes = ["a", "b", "absent"]
    truth = {0: {1: [box(0), box(28)]}, 1: {1: [box(0)]}}
    coco = COCO()
    annotations = []
    for cls, images in truth.items():
        for image, bounds in images.items():
            for bbox in bounds:
                annotations.append({"id": len(annotations) + 1, "image_id": image, "category_id": cls + 1,
                                    "bbox": list(bbox.values()), "area": 1600, "iscrowd": 0})
    coco.dataset = {"info": {}, "images": [{"id": i, "width": 100, "height": 100} for i in (1, 2)],
                    "categories": [{"id": index + 1, "name": name} for index, name in enumerate(classes)],
                    "annotations": annotations}
    coco.createIndex()
    predicted = coco.loadRes([{"image_id": image, "category_id": cls + 1, "score": score,
                               "bbox": list(bbox.values())} for score, image, cls, bbox in predictions])
    reference = COCOeval(coco, predicted, "bbox")
    reference.evaluate()
    reference.accumulate()
    ours = calculate(truth, predictions, classes, .8, .5, confidence_thresholds=[.5, .95])
    for cls, row in enumerate(ours["per_class"]):
        values = reference.eval["precision"][:, :, cls, 0, -1]
        if cls == 2:
            assert row["ap50"] is None and row["ap50_95"] is None
        else:
            assert row["ap50"] == pytest.approx(values[0].mean())
            assert row["ap50_95"] == pytest.approx(values.mean())
    empty = calculate(truth, [], classes, .5, .5)
    assert empty["map50"] == empty["map50_95"] == 0
    assert empty["false_negatives"] == 3
