# Training

Submit an annotated [YOLO or COCO detection dataset](DATASET.md) and an ordered list of class names. The public [API](API.md) accepts architecture, seed, image size, batch size, epochs, optimizer, learning rate, augmentation and early-stopping settings. A server operator selects the execution device.

Check the progress endpoint during training. Its metrics describe the last saved epoch and include native training and validation losses when the trainer reports them. The model result includes final evaluation metrics for the best checkpoint and a separate last-epoch snapshot. A short synthetic smoke establishes runtime behavior. The held-out evaluation checks whether a trained model detects the synthetic rectangle class on images outside both training and validation.

Successful jobs register a private best checkpoint and keep the final checkpoint. The registry reports both checksums and the input archive checksum. The engine reloads the best checkpoint and confirms its class mapping before publishing the model ID. Keep registered checkpoint files within the engine-owned volume.

Set `mixed_precision` to request CUDA AMP. The worker compares finite full- and mixed-precision outputs on its current model using a generated input before accepting AMP. This check runs offline. CUDA numerical and checkpoint compatibility require the native device-specific acceptance run.

Progress separates sampled batch loss and learning rate, completed-epoch metrics and final metrics. Estimated remaining time uses the mean of completed epoch durations after the second epoch and stays unavailable before then. It estimates the remaining requested epochs and can change with native early stopping. The result records whether the trainer used float32 or CUDA AMP.
