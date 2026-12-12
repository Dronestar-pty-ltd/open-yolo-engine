# SPDX-License-Identifier: AGPL-3.0-only
"""A deliberately narrow, data-only YOLO detection ZIP format."""
import math
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from PIL import Image
import yaml

Image.MAX_IMAGE_PIXELS = 50_000_000
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$")

def materialize(archive: Path, dest: Path, classes: list[str], *, max_bytes: int = 8 * 1024**3, max_files: int = 50000):
    dest.mkdir(parents=True, exist_ok=False)
    images = {"train": {}, "val": {}}
    labels = {"train": {}, "val": {}}
    counts = {"train": [0] * len(classes), "val": [0] * len(classes)}
    seen = set()
    with zipfile.ZipFile(archive) as z:
        items = z.infolist()
        if not items or len(items) > max_files or sum(i.file_size for i in items) > max_bytes:
            raise ValueError("dataset archive exceeds limits or is empty")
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
            if item.is_dir():
                if len(parts) not in (1, 2) or parts[0] not in ("images", "labels") or (len(parts) == 2 and parts[1] not in images):
                    raise ValueError("unexpected dataset directory")
                continue
            if len(parts) != 3 or parts[0] not in ("images", "labels") or parts[1] not in images or not NAME.fullmatch(parts[2]):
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
    for split in images:
        if not images[split] or set(images[split]) != set(labels[split]):
            raise ValueError("each split requires images and exactly one label file per image")
        for stem, path in images[split].items():
            label = labels[split][stem]
            if path.stem != label.stem:
                raise ValueError("image and label stems must match exactly")
            with Image.open(path) as im:
                if im.format not in {"JPEG", "PNG"} or im.width * im.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("invalid or oversized image")
                im.verify()
            for row in label.read_text(encoding="utf-8").splitlines():
                if not row.strip():
                    continue
                a = row.split()
                if len(a) != 5 or not a[0].isdigit():
                    raise ValueError("expected class_id cx cy width height")
                cls = int(a[0]); x, y, w, h = map(float, a[1:])
                if cls >= len(classes) or not all(math.isfinite(v) for v in (x,y,w,h)) or not (0 < w <= 1 and 0 < h <= 1 and x-w/2 >= -1e-6 and x+w/2 <= 1+1e-6 and y-h/2 >= -1e-6 and y+h/2 <= 1+1e-6):
                    raise ValueError("invalid class or normalized box")
                counts[split][cls] += 1
        if any(n == 0 for n in counts[split]):
            raise ValueError("each declared class needs a positive example in train and val")
    # Never execute user YAML, external paths, Python or automatic dataset downloads.
    config = dest / "data.yaml"
    config.write_text(yaml.safe_dump({"path": str(dest.resolve()), "train": "images/train", "val": "images/val", "names": classes}, sort_keys=False), encoding="utf-8")
    return config, {s: {"images": len(images[s]), "objects_per_class": counts[s]} for s in images}
