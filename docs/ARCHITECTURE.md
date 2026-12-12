# Architecture

The FastAPI service authenticates each configured client and admits multipart uploads into a private job directory. SQLite records owner, job lifecycle and optional idempotency key. A filesystem lock allows one service worker per data volume.

The worker claims jobs from SQLite and starts a time-limited native subprocess with a restricted environment. The runtime validates uploaded data, constructs the trusted training configuration, and runs Ultralytics using the operator-selected CPU or CUDA device. The worker verifies registered checkpoint and prediction checksums. Training models use their job ID as the model version. Inference requests require a successful training model owned by the requester.

Jobs remain durable across service restarts. Pending jobs can continue after restart and interrupted jobs become failed or cancelled. The service removes uploaded inputs and scratch data once a job finishes and retains metadata, private execution logs, and verified artifacts according to the operator's storage policy. See [deployment](DEPLOYMENT.md) and [security](SECURITY.md).
