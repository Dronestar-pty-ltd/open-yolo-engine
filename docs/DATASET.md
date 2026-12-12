# Detection dataset format

Submit a ZIP containing native YOLO object-detection annotation data. All file paths are relative to the ZIP root. No wrapper directory, YAML, Python, URL, archive symlinks, or model files are accepted.

```text
images/train/train000.jpg
labels/train/train000.txt
images/val/val000.jpg
labels/val/val000.txt
```

Only JPEG/PNG images and UTF-8 TXT labels are accepted; names contain only ASCII letters, digits, underscore, dash and dot. Each image must have an exact stem-matched label file in the same split. Each label line consists of five whitespace-delimited fields:

```text
0 0.50 0.40 0.20 0.10
```

These are `class_id center_x center_y width height`. Coordinates are normalized to image dimensions, not pixels. Width and height must be positive, boxes must remain inside the image, and all values must be finite. Class IDs are zero-based indices into the ordered `classes` configuration. An empty label file represents an explicitly reviewed negative image, not missing annotation evidence. Every class requires positive examples in both training and validation; the split must be established by the caller. Never randomly split adjacent video frames across sets without checking leakage. Use a held-out evaluation dataset in a later inference run; this release trains and reports native validation metrics only.

The service verifies path safety, file types, image integrity, class IDs, box ranges, exact image/label correspondence, and basic split/class coverage. It writes a trusted dataset YAML inside the job's private directory. It never executes user-supplied configuration. Expanded archive limit: 8 GiB, 50,000 entries. Image pixel limit: 50 million. Individual label files: 2 MB. Request limit is configurable, default 512 MiB plus multipart overhead. Larger datasets should use future verified object-storage ingestion rather than bypass these bounds.

`python -m examples.make_demo /tmp/demo` creates a deterministic synthetic 8-train/4-val rectangle dataset and sample image. No external assets are required.
