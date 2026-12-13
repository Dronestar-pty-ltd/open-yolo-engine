# SPDX-License-Identifier: AGPL-3.0-only
"""A deliberately narrow, data-only YOLO detection ZIP format."""
import math
import json
import hashlib
import re
import shutil
import stat
import struct
import zipfile
from pathlib import Path, PurePosixPath
from PIL import Image
import yaml
from .failures import Failure, JobError

Image.MAX_IMAGE_PIXELS = 50_000_000
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$")

def materialize(archive: Path, dest: Path, classes: list[str], *, dataset_format="yolo",
                max_bytes: int = 8 * 1024**3, max_files: int = 50000,
                evaluation_split: str | None = None, membership: list | None = None):
    dest.mkdir(parents=True, exist_ok=False)
    splits = ("train", "val", "test")
    images = {split: {} for split in splits}
    labels = {split: {} for split in splits}
    annotations = {}
    groups = {}
    counts = {split: [0] * len(classes) for split in splits}
    directories = {"images", "labels" if dataset_format == "yolo" else "annotations"}
    seen = set()
    with zipfile.ZipFile(archive) as z:
        items = z.infolist()
        if not items or len(items) > max_files or sum(i.file_size for i in items) > max_bytes:
            raise JobError(Failure.DATASET_LIMIT, "dataset archive exceeds limits or is empty")
        for item in items:
            raw = item.filename
            p = PurePosixPath(raw)
            parts = p.parts
            mode = (item.external_attr >> 16) & 0o170000
            if p.is_absolute() or ".." in parts or "\\" in raw or not parts or raw != str(p) + ("/" if item.is_dir() else "") or mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError("invalid archive entry")
            if raw.casefold() in seen:
                raise ValueError("duplicate archive path")
            seen.add(raw.casefold())
            if raw == "groups.json":
                if item.is_dir() or item.file_size > 4 * 1024**2:
                    raise JobError(Failure.DATASET_LIMIT, "invalid group manifest size")
                groups = json.loads(z.read(item))
                if not isinstance(groups, dict) or any(not isinstance(group, str) or not NAME.fullmatch(group)
                                                      for group in groups.values()):
                    raise ValueError("invalid group manifest")
                continue
            if item.is_dir():
                if (parts[0] not in directories or len(parts) > 2
                        or (len(parts) == 2 and (parts[0] == "annotations" or parts[1] not in images))):
                    raise ValueError("unexpected dataset directory")
                continue
            if len(parts) == 2 and parts[0] == "annotations" and dataset_format == "coco":
                split = Path(parts[1]).stem
                if split not in splits or parts[1] != f"{split}.json" or item.file_size > 16 * 1024**2:
                    raise ValueError("unexpected or oversized COCO annotation file")
                annotations[split] = json.loads(z.read(item))
                continue
            if len(parts) != 3 or parts[0] not in directories - {"annotations"} or parts[1] not in images or not NAME.fullmatch(parts[2]):
                raise ValueError("unexpected dataset file")
            kind, split, name = parts
            suffix = Path(name).suffix.lower()
            stem = Path(name).stem.casefold()
            target_map = images[split] if kind == "images" else labels[split]
            if stem in target_map or (kind == "images" and suffix not in IMAGE_EXTS) or (kind == "labels" and suffix != ".txt"):
                raise ValueError("unsupported file or duplicate stem")
            if kind == "labels" and item.file_size > 2_000_000:
                raise ValueError("label file exceeds limit")
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
            target_map[stem] = target
    content = {}
    group_splits = {}
    negatives = {}
    for split in splits:
        required = split == evaluation_split if evaluation_split else split != "test"
        if not required and not (images[split] or labels[split] or split in annotations):
            continue
        if dataset_format == "coco":
            labels[split] = convert_coco(annotations.get(split), images[split], classes, dest / "labels" / split)
        if not images[split] or set(images[split]) != set(labels[split]):
            raise JobError(Failure.INVALID_ANNOTATIONS, "each split requires one label file per image")
        negatives[split] = 0
        for stem, path in sorted(images[split].items()):
            label = labels[split][stem]
            if path.stem != label.stem:
                raise ValueError("image and label stems must match exactly")
            with Image.open(path) as im:
                if im.format not in {"JPEG", "PNG"} or im.width * im.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("invalid or oversized image")
                im.verify()
            with Image.open(path) as im:
                im.load()
                pixels = pixel_digest(im)
            boxes = read_boxes(label, len(classes))
            annotation_key = tuple(sorted(boxes))
            image_key = file_digest(path)
            previous = content.setdefault(pixels, (split, annotation_key))
            if previous[0] != split:
                raise JobError(Failure.DUPLICATE_SPLIT, "identical image occurs in different splits")
            if previous[1] != annotation_key:
                raise JobError(Failure.INVALID_ANNOTATIONS, "identical images have conflicting annotations")
            group = groups.pop(path.relative_to(dest).as_posix(), None)
            if group is not None and group_splits.setdefault(group, split) != split:
                raise JobError(Failure.DUPLICATE_SPLIT, "protected image group crosses splits")
            negatives[split] += not boxes
            if membership is not None:
                membership.append({"split": split, "image": path.name, "file_sha256": image_key,
                                   "pixels_sha256": pixels, "labels_sha256": file_digest(label),
                                   "annotations_sha256": hashlib.sha256(json.dumps(annotation_key).encode()).hexdigest(),
                                   "group": group, "negative": not boxes})
            for cls, *_ in boxes:
                counts[split][cls] += 1
        if evaluation_split is None and required and any(n == 0 for n in counts[split]):
            raise JobError(Failure.MISSING_COVERAGE, "each declared class needs a positive example in train and val")
    if groups:
        raise ValueError("group manifest references unknown images")
    # Never execute user YAML, external paths, Python or automatic dataset downloads.
    config = dest / "data.yaml"
    paths = {split: f"images/{split}" for split in splits if images[split]}
    config.write_text(yaml.safe_dump({"path": str(dest.resolve()), **paths, "names": classes}, sort_keys=False), encoding="utf-8")
    return config, {s: {"images": len(images[s]), "objects_per_class": counts[s],
                        "negative_images": negatives[s]} for s in paths}


def read_boxes(path, classes):
    boxes = []
    try:
        for row in path.read_text(encoding="utf-8").splitlines():
            if not row.strip():
                continue
            values = row.split()
            if len(values) != 5 or not values[0].isascii() or not values[0].isdigit():
                raise ValueError("expected class_id cx cy width height")
            cls = int(values[0])
            x, y, w, h = map(float, values[1:])
            if (cls >= classes or not all(math.isfinite(v) for v in (x, y, w, h))
                    or not (0 < w <= 1 and 0 < h <= 1 and x-w/2 >= -1e-6 and x+w/2 <= 1+1e-6
                            and y-h/2 >= -1e-6 and y+h/2 <= 1+1e-6)):
                raise ValueError("invalid class or normalized box")
            boxes.append((cls, x, y, w, h))
    except ValueError as exc:
        raise JobError(Failure.INVALID_ANNOTATIONS, "invalid YOLO labels") from exc
    return boxes


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_digest(image):
    """Hash decoded RGB and dimensions independently of container encoding and metadata."""
    digest = hashlib.sha256(struct.pack(">II", *image.size))
    # Bound scratch memory even when the image is near the decoded pixel limit.
    for top in range(0, image.height, 64):
        digest.update(image.crop((0, top, image.width, min(top + 64, image.height))).convert("RGB").tobytes())
    return digest.hexdigest()

def convert_coco(document, images, classes, dest):
    if not isinstance(document, dict):
        raise ValueError("COCO split requires an annotations object")
    categories = {}
    indices = {name: index for index, name in enumerate(classes)}
    for row in document["categories"]:
        raw_id, name = row["id"], row["name"]
        if type(raw_id) is not int or raw_id in categories or name not in indices:
            raise ValueError("invalid COCO category mapping")
        categories[raw_id] = indices[name]
    if sorted(categories.values()) != list(range(len(classes))):
        raise ValueError("COCO categories must match the configured class names one-to-one")
    by_id = {}
    matched = set()
    for row in document["images"]:
        image_id, name = row["id"], row["file_name"]
        if type(image_id) is not int or image_id in by_id or not NAME.fullmatch(name):
            raise ValueError("invalid COCO image reference")
        stem = Path(name).stem.casefold()
        if stem in matched or stem not in images or images[stem].name != name:
            raise ValueError("COCO filename must identify one image in this split")
        with Image.open(images[stem]) as im:
            if (row["width"], row["height"]) != im.size:
                raise ValueError("COCO image dimensions disagree with the upload")
            by_id[image_id] = (stem, *im.size, [])
        matched.add(stem)
    if matched != images.keys():
        raise ValueError("COCO images must list every upload in the split")
    annotation_ids = set()
    for row in document["annotations"]:
        annotation_id = row["id"]
        if type(annotation_id) is not int or annotation_id in annotation_ids or row.get("iscrowd", 0) != 0:
            raise ValueError("duplicate COCO annotation ID or unsupported crowd annotation")
        annotation_ids.add(annotation_id)
        _, width, height, labels = by_id[row["image_id"]]
        cls = categories[row["category_id"]]
        box = row["bbox"]
        if len(box) != 4 or any(type(v) not in {int, float} or not math.isfinite(v) for v in box):
            raise ValueError("invalid COCO bounding box")
        x, y, w, h = box
        labels.append(f"{cls} {(x + w/2)/width} {(y + h/2)/height} {w/width} {h/height}\n")
    dest.mkdir(parents=True, exist_ok=False)
    converted = {}
    for stem, _, _, rows in by_id.values():
        path = dest / (images[stem].stem + ".txt")
        path.write_text("".join(rows), encoding="utf-8")
        converted[stem] = path
    return converted
