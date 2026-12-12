# Security and operation

This is a development candidate intended for isolated, trusted evaluation. Do not expose it directly to the public internet or operate it on sensitive/customer data before the release gates are met.

## Trust boundary

- The application accepts raw uploaded data only. No remote URLs, model uploads, executable user configuration or arbitrary framework flags. Only checkpoints created by the service are opened, and their hashes are checked before inference.
- Unique bearer tokens map to client identities. Tokens are configured at runtime in `ENGINE_API_KEYS` as a JSON object, never embedded in source or images. Keep token values at least 32 randomly generated ASCII characters; revoke by replacing configuration and restarting when no jobs are active. Never reassign an old client ID to a different principal without removing/reassigning its data safely.
- Jobs, result metadata and model references are owner-scoped in SQLite. The configured worker pools claim jobs atomically. The native subprocess receives a restricted environment. Use dedicated instances and volumes for separate trust boundaries.
- Use an external TLS reverse proxy with request-body limits, request timeouts, rate limiting and header normalization. The internal Uvicorn listener is plaintext. Do not expose it without that boundary. The Python client requires HTTPS except explicit loopback tests.
- Disable runtime outbound network access; network isolation is required to avoid unsolicited downloads or telemetry. Native scratch training sets `pretrained=False`, `amp=False` and `YOLO_AUTOINSTALL=false`, and turns off Ultralytics sync. Those settings alone do not prove that no external code path will attempt network access. Prove no-egress execution with a real smoke test.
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

`GET /health` means API process is alive, not that inference works. `GET /ready` reports package presence only; acceptance must execute native training and inference. The service does not include its own user-facing account portal, billing, cloud scheduler, or shared consumer identity system. The API credential is a service credential, not an end-user credential.

Before release: resolve dependency provenance, complete lock/SBOM and vulnerability scan, verify runtime image and source offer, test real CPU and GPU execution, validate interruption and retention under load, commission OS-level isolation and quota/egress policies appropriate for the intended trust model, and complete model/source licensing review.

For separate trust boundaries, allocate a dedicated engine instance and data volume to each boundary. Set an external volume quota for all job files and derived scratch, and restrict the worker container's egress. The staged upload limit covers reserved staging data per client. Job artifacts and extracted scratch count against the volume quota.

The optional `ENGINE_WORKER_SANDBOX=landlock` CPU policy requires Linux Landlock ABI 6. It restricts a worker to its job directory, explicitly authorized checkpoint and required runtime paths, and blocks TCP and cross-domain signals and abstract Unix sockets. Deploy it with container PID and filesystem controls and a separate egress policy. The dedicated deployment remains the supported trust boundary while multitenant isolation is under validation.
