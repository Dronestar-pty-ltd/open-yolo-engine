# Workers and resource policy

The default service uses one worker. Set `ENGINE_CPU_TRAINING_WORKERS` to 1–8 to increase the CPU pool. Setting `ENGINE_CPU_INFERENCE_WORKERS` or `ENGINE_CPU_EVALUATION_WORKERS` to 1–8 reserves CPU workers for that job type. Validation shares the training pool. A service configured with a CUDA device has one worker for that device and can use separate CPU inference or evaluation workers. Give each instance an explicit device allocation.

SQLite atomically claims each queued job and stores an attempt ID, device, start time, heartbeat and end time. The file lock prevents simultaneous service processes on the same volume. The job resource route reports heartbeat staleness independently of progress. On restart the engine reconciles incomplete attempts before taking new work. Interrupted attempts become terminal and require deliberate resubmission. Reuse the original idempotency key to recover its existing ID.

Set `ENGINE_NATIVE_MEMORY_BYTES` for an optional per-process virtual memory limit. Container CPU, memory, PID, upload, storage and egress limits are configured independently. Set `ENGINE_MAX_CONCURRENT_UPLOADS` to cap concurrent multipart and chunk operations and `ENGINE_STAGED_BYTES_PER_CLIENT` for each client's staged dataset reservation.

Inference reports checkpoint load time, processing time and throughput, and Linux peak resident memory. Batching reuses a model within one job. A new job verifies and loads the checkpoint again.

The service supervisor restarts a lane after the worker thread has exited and associated attempt state has been reconciled. A stale heartbeat does not release or rerun a live attempt. Interrupted training is terminal. Process deadlines and process-group cleanup apply before the lane can claim another job.
