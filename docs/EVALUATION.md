# Evaluation

Submit a labelled dataset to `POST /v1/evaluation/jobs` with the ID of a registered model you own. Choose `train`, `val` or `test` in the configuration. The default is `test`. An archive may contain only the selected split. Explicit negatives use empty label files. The evaluator uses the model's registered class order.

```python
job = client.evaluate("test.zip", model_id=model_id, split="test", confidence=0.25, match_iou=0.5)
assessment = client.wait(job["id"])
print(assessment["metrics"])
```

The checkpoint remains immutable and is verified by SHA-256. The engine computes TP, FP and FN using one-to-one, class-aware matching in confidence order. Operating-point precision, recall and F1 use `confidence` and `match_iou`. Up to 16 additional `confidence_thresholds` return operating-point results from the same predictions. AP uses detections admitted by `confidence_floor` (default 0.001) and an interpolated 101-point precision curve. AP50–95 is the arithmetic mean at IoU 0.50 through 0.95 in increments of 0.05. mAP averages classes with at least one annotation. Classes with no annotations report null AP and still contribute to the aggregate false-positive count.

The result reports model and dataset hashes, the selected split, counts, per-class metrics, device and elapsed time. Its `detection_policy` contains the effective candidate cap, native NMS IoU, image resolution, tile geometry, limits, merge method, class filter and confidence floor. Match an inference request's `confidence` to that floor for prediction parity. The policy and ordered original-coordinate prediction sequence each have a SHA-256 identifier. Matching IoU applies solely to scoring. The metric implements greedy matching and 101-point interpolation with no crowd, area-range, or COCO maximum-detection buckets.

Models registered with a dataset manifest report `training_set` or `validation_set` for matching source images and annotations. `verified_held_out` means the selected test images, decoded pixels, derived tile pixels and supplied groups did not overlap the original training or validation membership. A conflicting annotation, a mixed independent and reused split, or test overlap returns job error `evaluation_leakage`. Historical checkpoints and independent datasets submitted under `train` or `val` report `unverified_independent` when appropriate. The engine checks exact decoded content, and the caller remains responsible for near-duplicates, missing group annotations and any use of the data outside the service.
