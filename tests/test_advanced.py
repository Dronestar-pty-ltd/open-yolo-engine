# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import io
import json
import zipfile

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from engine.app import Config, create_app
from engine.contracts import TrainingTiles
from engine.dataset import materialize
from engine.evaluation import calculate
from engine.failures import Failure, JobError
from engine.provenance import MANIFEST, classify_evaluation, write_membership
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


def test_model_provenance_across_archive_encodings_and_groups(tmp_path):
    source, _ = make_demo(tmp_path / "fixture")
    original = tmp_path / "original-with-group.zip"
    with zipfile.ZipFile(source) as saved, zipfile.ZipFile(original, "w") as out:
        train_image = next(name for name in saved.namelist() if name.startswith("images/train/"))
        for name in saved.namelist():
            out.writestr(name, saved.read(name))
        wide = io.BytesIO()
        Image.new("RGB", (224, 128), "#f1dede").save(wide, format="PNG")
        out.writestr("images/train/wide.png", wide.getvalue())
        out.writestr("labels/train/wide.txt", "0 .5 .5 .5 .5\n")
        out.writestr("groups.json", json.dumps({train_image: "protected-series"}))
        image_bytes = saved.read(train_image)
    membership = []
    data, _ = materialize(original, tmp_path / "datasets", ["rectangle"], membership=membership)
    from engine.tiling import derive
    _, tiled = derive(data.parent, tmp_path / "tiles", tmp_path / "tile-manifest.jsonl", ["rectangle"],
                      TrainingTiles(width=128, height=128), seed=7)
    classes, checkpoint = ["rectangle"], "a" * 64
    checksum = write_membership(tmp_path, {"model_sha256": checkpoint, "classes": classes}, membership, tiled)
    request = {"membership": str(tmp_path / MANIFEST), "membership_sha256": checksum,
               "checkpoint_sha256": checkpoint, "model_classes": classes}
    assert classify_evaluation(request, membership, "train") == "training_set"
    assert classify_evaluation(request, membership, "val") == "validation_set"

    def evaluate_archive(name, payload, group=None):
        archive = tmp_path / f"{name}.zip"
        key = "images/test/renamed.png"
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr(key, payload)
            out.writestr("labels/test/renamed.txt", "")
            if group:
                out.writestr("groups.json", json.dumps({key: group}))
        rows = []
        _, stats = materialize(archive, tmp_path / name, classes, evaluation_split="test", membership=rows)
        assert stats["test"]["negative_images"] == 1
        return rows

    buffer = io.BytesIO()
    Image.open(io.BytesIO(image_bytes)).save(buffer, format="PNG", compress_level=0)
    assert buffer.getvalue() != image_bytes
    reencoded = evaluate_archive("reencoded", buffer.getvalue())
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), "#fedcba").save(buffer, format="PNG")
    grouped = evaluate_archive("shared-group", buffer.getvalue(), "protected-series")
    independent = evaluate_archive("unrelated", buffer.getvalue())
    for evaluation in (reencoded, grouped):
        with pytest.raises(JobError) as rejected:
            classify_evaluation(request, evaluation, "test")
        assert rejected.value.code == Failure.EVALUATION_LEAKAGE
    assert classify_evaluation(request, independent, "test") == "verified_held_out"
    assert classify_evaluation({}, reencoded, "test") == "unverified_independent"
    tile = next(row for row in map(json.loads, (tmp_path / MANIFEST).read_text().splitlines())
                if row["kind"] == "tile" and row["image"] == "wide.png")
    tile_only = [{"split": "test", "group": None, "pixels_sha256": tile["tile_pixels_sha256"]}]
    with pytest.raises(JobError) as rejected:
        classify_evaluation(request, tile_only, "test")
    assert rejected.value.code == Failure.EVALUATION_LEAKAGE
    (tmp_path / MANIFEST).write_text("corrupted")
    with pytest.raises(JobError) as rejected:
        classify_evaluation(request, independent, "test")
    assert rejected.value.code == Failure.CHECKPOINT_INTEGRITY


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


def test_staged_corruption_is_rejected_at_admission(tmp_path):
    token = "x" * 40
    headers = {"Authorization": "Bearer " + token}
    config = Config(tmp_path / "state", {"owner": token}, "https://example.org/source")
    archive, _ = make_demo(tmp_path / "fixture")
    data = archive.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    with TestClient(create_app(config)) as client:
        started = client.post("/v1/uploads", headers=headers, json={"size": len(data), "sha256": checksum})
        identifier = started.json()["id"]
        path = "/v1/uploads/" + identifier
        chunk_headers = headers | {"Upload-Offset": "0", "Upload-Sha256": checksum}
        assert client.patch(path, content=data, headers=chunk_headers).status_code == 200
        assert client.post(path + "/complete", headers=headers).json()["state"] == "ready"
        file = config.root / "uploads" / identifier
        file.chmod(0o600)
        file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        assert client.post(path + "/jobs/validation", json={"classes": ["rectangle"]},
                           headers=headers).status_code == 409
        assert client.get("/v1/jobs", headers=headers).json()["jobs"] == []
        assert not any((config.root / "jobs").iterdir())


def test_model_retirement_and_active_input_record(tmp_path):
    from engine.store import Store

    store = Store(tmp_path)
    model, active, failed = "a" * 32, "b" * 32, "c" * 32
    assert store.create(model, "owner", "training", 5)
    assert store.claim()["id"] == model
    assert store.finish(model, "succeeded")
    assert store.create(active, "owner", "inference", 5, model_id=model, input_size=60, input_quota=100)
    with pytest.raises(OverflowError):
        store.create(failed, "owner", "evaluation", 5, model_id=model, input_size=41, input_quota=100)
    assert not store.retire_model(model, "owner")
    with pytest.raises(LookupError):
        store.retire_model(model, "other")
    assert store.claim()["id"] == active
    assert store.finish(active, "succeeded")
    assert store.retire_model(model, "owner")
    assert store.list_models("owner") == []
    with pytest.raises(LookupError):
        store.create(failed, "owner", "evaluation", 5, model_id=model, input_size=41, input_quota=100)
    folder = tmp_path / model
    folder.mkdir()
    for name in ("model.pt", "last.pt", "dataset-membership.jsonl", "result.json"):
        (folder / name).touch()
    store.clean_retired(tmp_path)
    assert sorted(item.name for item in folder.iterdir()) == ["dataset-membership.jsonl", "result.json"]
    assert store.mark_deleted(active, "owner")
