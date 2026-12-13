# Detection dataset format

Submit a ZIP containing object-detection annotations and the referenced images. All paths are relative to the ZIP root.

## YOLO

```text
images/train/train000.jpg
labels/train/train000.txt
images/val/val000.jpg
labels/val/val000.txt
images/test/test000.jpg
labels/test/test000.txt
```

Only JPEG/PNG images and UTF-8 TXT labels are accepted; names contain only ASCII letters, digits, underscore, dash and dot. Each image must have an exact stem-matched label file in the same split. Each label line consists of five whitespace-delimited fields:

```text
0 0.50 0.40 0.20 0.10
```

The values are `class_id center_x center_y width height`, with dimensions normalized to the image. Boxes must be finite, positive and contained within the image. Class IDs index the ordered `classes` configuration from zero. Include an empty label file for an explicit negative example. Every class must appear in both training and validation. The optional test split is reserved for evaluation and does not enter training or validation.

## COCO

Set `dataset_format` to `coco`. Keep the same `images/train`, `images/val` and optional `images/test` structure. Put the standard detection JSON for each split at `annotations/train.json`, `annotations/val.json` and, if present, `annotations/test.json`. A split file contains `images`, `categories` and `annotations`. Use a flat filename in each image entry and record its actual width and height.

Each category name must match one entry in the training configuration. COCO category IDs may be sparse and are mapped to the configured zero-based order. The engine converts COCO pixel-space `[x, y, width, height]` boxes into normalized YOLO labels. Use individual bounding boxes with `iscrowd: 0`. COCO JSON files have a 16 MiB size limit each.

## Validation

The service verifies path safety, file types, image integrity, class IDs, box ranges, exact image/label correspondence, and basic split/class coverage. It writes a trusted dataset YAML inside the job's private directory. It never executes user-supplied configuration. Expanded archive limit: 8 GiB, 50,000 entries. Image pixel limit: 50 million. Individual label files: 2 MB. Request limit is configurable, default 512 MiB plus multipart overhead. Larger datasets should use future verified object-storage ingestion rather than bypass these bounds.

`python -m examples.make_demo /tmp/demo` creates a deterministic synthetic 8-train/4-val rectangle dataset and sample image. No external assets are required.

## Split integrity and derivation

The engine hashes decoded RGB pixels and rejects exact duplicates across splits. Identical pixels within one split require identical normalized annotations. Add a root-level `groups.json` object mapping path names such as `images/train/camera01.png` to a group ID. A named group must stay in one split. The engine preserves the supplied assignments. Empty labels identify explicit negative examples.

The optional training `tiles` configuration defines width, height, overlap, minimum visible area fraction, minimum box dimensions in pixels, negative fraction, per-image tile cap and derived-byte cap. The training seed controls negative sampling. Derivation applies to train and validation. Tiles containing a visible fragment that falls below an annotation threshold are discarded together with their labels. This avoids training on visible but unlabelled fragments. The preparation summary records tile and object counts and a manifest SHA-256. The retained job-local manifest records tile bounds, source image hashes, source-label file hashes, original box indices, and tile and label hashes.

## Dataset membership

A registered model retains a private membership manifest after its uploaded and materialized datasets are removed. The model result exposes the manifest SHA-256. The manifest binds the original archive, source file hashes, normalized RGB pixel hashes, labels, annotations, split, supplied group IDs, negatives and derived tile records to the best checkpoint. Pixel equality is exact and can survive a lossless re-encoding. It cannot detect every visually similar or transformed image.
