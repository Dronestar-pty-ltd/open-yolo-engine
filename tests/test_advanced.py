# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import zipfile

from fastapi.testclient import TestClient
import pytest

from engine.app import Config, create_app
from engine.contracts import TrainingTiles
from engine.dataset import materialize
from engine.evaluation import calculate
from engine.failures import Failure, JobError
from engine.tiling import visible_boxes
from engine import runtime
from engine.contracts import Predict
from examples.make_demo import make_demo


def test_dataset_leakage_and_explicit_negative(tmp_path):
    baseline, image = make_demo(tmp_path / "fixture")
    copied = tmp_path / "leaked.zip"
    with zipfile.ZipFile(baseline) as saved, zipfile.ZipFile(copied, "w") as archive:
        for item in saved.namelist():
            archive.writestr(item, saved.read(item))
        archive.write(image, "images/test/duplicate.png")
        archive.writestr("labels/test/duplicate.txt", "")
    with pytest.raises(JobError) as rejected:
        materialize(copied, tmp_path / "out", ["rectangle"])
    assert rejected.value.code == Failure.DUPLICATE_SPLIT
    with zipfile.ZipFile(copied, "w") as archive:
        archive.write(image, "images/test/negative.png")
        archive.writestr("labels/test/negative.txt", "")
    _, summary = materialize(copied, tmp_path / "evaluate", ["rectangle"], evaluation_split="test")
    assert summary["test"]["negative_images"] == 1


def test_boundary_fragment_never_becomes_negative():
    settings = TrainingTiles(width=128, height=128, minimum_visible=.6)
    boxes = [(0, .5, .5, .25, .25)]
    assert visible_boxes(boxes, 256, 128, (0, 0, 128, 128), settings) is None
    retained = visible_boxes(boxes, 256, 128, (64, 0, 192, 128), settings)
    assert retained == [(0, 0, .5, .5, .5, .25)]
    assert visible_boxes(boxes, 256, 128, (0, 0, 64, 128), settings) == []


def test_ranked_ap_and_operating_point_distinguish_duplicates():
    box = {"x": 0, "y": 0, "width": 10, "height": 10}
    report = calculate({0: {0: [box]}, 1: {1: [box]}},
                       [(.95, 2, 0, box), (.9, 0, 0, box), (.8, 0, 0, box), (.4, 1, 1, box)],
                       ["one", "two"], .5, .5)
    assert (report["true_positives"], report["false_positives"], report["false_negatives"]) == (1, 2, 1)
    assert report["per_class"][0]["ap50"] == .5
    assert report["per_class"][1]["ap50"] == 1
    assert report["map50"] == .75


def test_edge_policy_reconciles_contained_fragment_that_iou_keeps(monkeypatch):
    import numpy as np

    frame = np.zeros((128, 192, 3), dtype=np.uint8)
    frame[:, 64, 0] = 1
    def predict(_, tile, *args):
        anchor = tile[0, 0, 0]
        box = {"x": 118, "y": 10, "width": 10, "height": 20} if not anchor else {
            "x": 54, "y": 10, "width": 35, "height": 20,
        }
        return {"detections": [{"class_id": 0, "confidence": .95 if not anchor else .8, "bbox": box}]}
    monkeypatch.setattr(runtime, "frame_result", predict)
    config = Predict(model_id="a"*32, tile_size=128, tile_overlap=64)
    ordinary = runtime.tiled_frame(None, frame, config, "cpu", 0)
    reconciled = runtime.tiled_frame(None, frame, config.model_copy(update={"tile_merge": "edge_containment"}), "cpu", 0)
    assert len(ordinary["detections"]) == 2
    assert [row["bbox"]["width"] for row in reconciled["detections"]] == [35]


def test_upload_resume_checksum_quota_ownership_and_pagination(tmp_path):
    token, other = "a"*40, "b"*40
    auth, outsider = {"Authorization": f"Bearer {token}"}, {"Authorization": f"Bearer {other}"}
    archive, _ = make_demo(tmp_path / "fixture")
    content = archive.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    cfg = Config(tmp_path / "state", {"owner": token, "other": other}, "https://example.org/source",
                 staged_bytes_per_client=len(content))

    with TestClient(create_app(cfg)) as client:
        init = {"size": len(content), "sha256": digest}
        upload = client.post("/v1/uploads", headers=auth, json=init)
        assert upload.status_code == 201
        uri = "/v1/uploads/" + upload.json()["id"]
        assert client.post("/v1/uploads", headers=auth, json=init).status_code == 409
        assert client.get(uri, headers=outsider).status_code == 404
        half = len(content) // 2
        headers = auth | {"Upload-Offset": "0", "Upload-Sha256": hashlib.sha256(content[:half]).hexdigest()}
        assert client.patch(uri, headers=headers, content=b"wrong bytes").status_code == 409
        assert client.patch(uri, headers=headers, content=content[:half]).json()["offset"] == half
        assert client.patch(uri, headers=headers, content=content[:half]).status_code == 409
        assert client.post(uri + "/complete", headers=auth).status_code == 409

    with TestClient(create_app(cfg)) as client:
        assert client.get(uri, headers=auth).json()["offset"] == half
        headers = auth | {"Upload-Offset": str(half), "Upload-Sha256": hashlib.sha256(content[half:]).hexdigest()}
        assert client.patch(uri, headers=headers, content=content[half:]).json()["offset"] == len(content)
        assert client.post(uri + "/complete", headers=auth).json()["state"] == "ready"
        for index in range(2):
            r = client.post(uri + "/jobs/validation", headers=auth | {"Idempotency-Key": f"validation-{index}"},
                            json={"classes": ["rectangle"]})
            assert r.status_code == 202, r.text
        first = client.get("/v1/jobs?kind=validation&limit=1", headers=auth).json()
        second = client.get("/v1/jobs", headers=auth, params={"cursor": first["next_cursor"], "kind": "validation"}).json()
        assert first["jobs"][0]["id"] != second["jobs"][0]["id"]
        assert client.get("/v1/jobs", headers=outsider).json()["jobs"] == []
        assert client.delete(uri, headers=auth).status_code == 204
