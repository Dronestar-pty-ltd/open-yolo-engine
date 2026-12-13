# Security and operation

This is a development candidate intended for isolated, trusted evaluation. Do not expose it directly to the public internet or operate it on sensitive/customer data before the release gates are met.

## Trust boundary

- The application accepts raw uploaded data only. No remote URLs, model uploads, executable user configuration or arbitrary framework flags. Only checkpoints created by the service are opened, and their hashes are checked before inference.
- Unique bearer tokens map to client identities. Tokens are configured at runtime in `ENGINE_API_KEYS` as a JSON object, never embedded in source or images. Keep token values at least 32 randomly generated ASCII characters; revoke by replacing configuration and restarting when no jobs are active. Never reassign an old client ID to a different principal without removing/reassigning its data safely.
- Jobs, result metadata and model references are owner-scoped in SQLite. The configured worker pools claim jobs atomically. The native subprocess receives a restricted environment. Use dedicated instances and volumes for separate trust boundaries.
- Use an external TLS reverse proxy with request-body limits, request timeouts, rate limiting and header normalization. The internal Uvicorn listener is plaintext. Do not expose it without that boundary. The Python client requires HTTPS except explicit loopback tests.
- Disable runtime outbound network access. Scratch training sets `pretrained=False` and `YOLO_AUTOINSTALL=false` and turns off Ultralytics sync. CUDA mixed precision is opt-in and uses an offline probe. Exercise it in the network-disabled acceptance container.
- The Docker candidate runs as a non-root user. Prefer read-only root filesystem, bounded temporary storage, no host Docker socket, dropped capabilities, no-new-privileges, bounded CPU/RAM/PIDs, dedicated volume and GPU assignment where applicable. Do not mount host source or secrets.
- Queue depth, upload size, ZIP extraction, per-client admission and subprocess time can be bounded. Configure an external volume quota and use the offline retention command to remove expired records and artifacts. Abrupt interruption of an upload can leave an unregistered directory. Data and logs require private storage and an operator retention policy. Keep request payloads and tokens out of service logs.

## Configuration

| Variable | Required / meaning |
| --- | --- |
| `ENGINE_API_KEYS` | Required JSON object of client IDs and independent secrets. |
| `ENGINE_SOURCE_URL` | Required HTTPS corresponding-source URL for the actual deployment. |
| `ENGINE_DATA_DIR` | Persistent private directory, default `/data`. |
| `ENGINE_DEVICE` | `cpu` or zero-based CUDA index in the container, default `cpu`. No automatic CPU fallback for a requested GPU. |
| `ENGINE_MAX_UPLOAD_BYTES` | Default 536870912. |
| `ENGINE_MAX_ACTIVE` | Default 16 queued + running jobs per instance. |
| `ENGINE_MAX_ACTIVE_PER_CLIENT` | Optional active job cap per client up to the global queue limit. |
| `ENGINE_TIMEOUT_SECONDS` | Default 86400 per job. |
| `ENGINE_STAGED_BYTES_PER_CLIENT` | Staging reservation limit, default 8 GiB. |
| `ENGINE_ACTIVE_INPUT_BYTES_PER_CLIENT` | Active-job input reservation limit, default 16 GiB. |
| `ENGINE_MAX_CONCURRENT_UPLOADS` | Concurrent inbound request limit, default 4. |

`GET /health` reports API liveness. `GET /ready` also reports storage and worker readiness, dependency imports and whether the configured device completed a startup tensor allocation. Native training and inference acceptance requires the separate runtime harness.

Before release: resolve dependency provenance, complete lock/SBOM and vulnerability scan, verify runtime image and source offer, test real CPU and GPU execution, validate interruption and retention under load, commission OS-level isolation and quota/egress policies appropriate for the intended trust model, and complete model/source licensing review.

For separate trust boundaries, allocate a dedicated engine instance and data volume to each boundary. Use a filesystem or volume quota as the enforceable bound on total retained and temporary storage. The application separately budgets staging reservations and active input reservations. Expanded data, derivatives, logs, checkpoints, predictions, metadata and admission-time writes consume storage on the same quota-bound volume. The ready upload is verified at admission. On copy-on-write filesystems it can be cloned into a new inode to share data blocks safely, with a verified byte copy elsewhere.

The optional `ENGINE_WORKER_SANDBOX=landlock` CPU policy requires Linux Landlock ABI 6. It restricts a worker to its job directory, explicitly authorized checkpoint and evaluation manifest, and required runtime paths. It blocks TCP and cross-domain signals and abstract Unix sockets. Confined training uses in-process threads for the Ultralytics label scan to avoid a shared-memory semaphore. Use container PID and filesystem controls with a separate egress policy. Dedicated instances and volumes remain the supported trust boundary.
