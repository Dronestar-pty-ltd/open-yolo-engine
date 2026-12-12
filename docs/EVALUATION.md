# Evaluation

Submit a labelled dataset to `POST /v1/evaluation/jobs` with the ID of a registered model you own. Choose `train`, `val` or `test` in the configuration. The default is `test`. An archive may contain only the selected split. Explicit negatives use empty label files. The evaluator uses the model's registered class order.

```python
job = client.evaluate("test.zip", model_id=model_id, split="test", confidence=0.25, match_iou=0.5)
assessment = client.wait(job["id"])
print(assessment["metrics"])
```

The checkpoint remains immutable and is verified by SHA-256. The engine computes TP, FP and FN using one-to-one, class-aware matching in confidence order. Reported operating-point precision, recall and F1 use `confidence` and `match_iou`. AP uses the detections admitted by the fixed confidence floor 0.001 and an interpolated 101-point precision curve. AP50–95 is the arithmetic mean at IoU 0.50 through 0.95 in increments of 0.05. mAP averages classes with at least one annotation. Classes with no annotations report null AP and still contribute to the aggregate false-positive count.

The result reports model and dataset hashes, selected split, image and annotation counts, evaluation settings, per-class metrics, device and elapsed time. The per-image detection cap is 300. The result describes the implemented matching scheme without COCO crowd or area categories. Set `tile_size` and `tile_overlap` to evaluate tiled detections in original-image coordinates. For a held-out result, keep the supplied test data outside training, checkpoint selection and tuning.
