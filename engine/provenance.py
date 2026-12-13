# SPDX-License-Identifier: AGPL-3.0-only
"""Checkpoint-bound dataset membership and evaluation independence checks."""
import json
from pathlib import Path

from .dataset import file_digest
from .failures import Failure, JobError

MANIFEST = "dataset-membership.jsonl"


def write_membership(job, header, membership, derivation):
    path = job / MANIFEST
    with path.open("x", encoding="utf-8") as stream:
        def record(kind, fields):
            stream.write(json.dumps({"kind": kind, **fields}, sort_keys=True, separators=(",", ":")) + "\n")

        record("header", {"version": 1, **header})
        for image in membership:
            record("source", image)
        if derivation:
            with (job / "tile-manifest.jsonl").open() as tiles:
                next(tiles)  # The header is already represented by the preparation settings.
                for line in tiles:
                    record("tile", json.loads(line))
    return file_digest(path)


def verify_manifest(path, expected_digest, model_sha256, classes, dataset_sha256=None):
    if not path.is_file() or file_digest(path) != expected_digest:
        raise JobError(Failure.CHECKPOINT_INTEGRITY, "dataset provenance unavailable or modified")
    with path.open() as stream:
        header = json.loads(next(stream))
    if (header.get("kind") != "header" or header.get("version") != 1
            or header.get("model_sha256") != model_sha256 or header.get("classes") != classes
            or dataset_sha256 is not None and header.get("dataset_sha256") != dataset_sha256):
        raise JobError(Failure.CHECKPOINT_INTEGRITY, "dataset provenance does not match the checkpoint")


def classify_evaluation(request, membership, split):
    expected = request.get("membership_sha256")
    if expected is None:
        return "unverified_independent"
    path = Path(request["membership"])
    verify_manifest(path, expected, request["checkpoint_sha256"], request["model_classes"])

    sources, tiles, groups = {}, set(), set()
    with path.open() as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            if row["split"] not in {"train", "val"}:
                continue
            if row["kind"] == "source":
                sources[row["pixels_sha256"]] = row
                if row["group"] is not None:
                    groups.add(row["group"])
            else:
                tiles.add(row["tile_pixels_sha256"])
    reuse = 0
    selected = [row for row in membership if row["split"] == split]
    for row in selected:
        source = sources.get(row["pixels_sha256"])
        if source is not None:
            if source["annotations_sha256"] != row["annotations_sha256"]:
                raise JobError(Failure.EVALUATION_LEAKAGE, "previously used image has conflicting annotations")
            if source["split"] == split:
                reuse += 1
                continue
        if source is not None or row["group"] in groups or row["pixels_sha256"] in tiles:
            raise JobError(Failure.EVALUATION_LEAKAGE, "evaluation overlaps training or validation membership")
    if reuse:
        if reuse != len(selected):
            raise JobError(Failure.EVALUATION_LEAKAGE, "evaluation mixes original and independent images")
        return {"train": "training_set", "val": "validation_set"}[split]
    return "verified_held_out" if split == "test" else "unverified_independent"
