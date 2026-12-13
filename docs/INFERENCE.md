# Inference

Use a successful training model ID from your own registry. Inference handles JPEG or PNG, a ZIP of images, or a supported local video. The returned results are available as NDJSON or a JSON array. Each record uses coordinates in the original decoded image, with a top-left origin. See the [API reference](API.md) for options and examples.

For large images, set `tile_size` and `tile_overlap`. The engine covers the image including its right and bottom edges, runs detection on each tile, and translates predictions to the full image. Class-aware non-maximum suppression keeps the higher-confidence box when same-class boxes exceed the configured IoU threshold. The engine caps tile count and candidate detections per image. Boxes clipped at tile edges can have less overlap and may survive reconciliation. Performance and accuracy on real aerial datasets require separate validation.

The `frame_stride` setting samples every Nth decoded video frame, starting with frame zero. Video timestamps use the decoder presentation timeline when available. Each frame identifies its source, including nominal-FPS fallback. Tiling can be enabled on each sampled video frame. Batch images retain the ZIP entry order and include a filename and index. The result reports the model checksum, number of processed records, truncation, and elapsed processing time in seconds.

The default tile merge uses IoU. The optional `tile_merge=edge_containment` prefers complete boxes and removes a same-class fragment from a different overlapping tile when a complete box covers at least 90% of its area. A controlled clipped-box fixture distinguishes this policy from IoU. Closely nested objects may need IoU-only merging.

The result includes the complete effective detection policy and its SHA-256. The ordered prediction sequence also has a SHA-256 over original frame dimensions and detections. Match the admission confidence floor and other shared settings to compare predictions with evaluation. Video timestamps are in milliseconds. `timestamp_method` identifies the OpenCV FFmpeg position property or nominal FPS fallback for each returned video frame.
