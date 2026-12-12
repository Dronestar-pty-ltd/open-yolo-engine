# Security and operation

This is a development candidate intended for isolated, trusted evaluation. Do not expose it directly to the public internet or operate it on sensitive/customer data before the release gates are met.

## Trust boundary

- The application accepts raw uploaded data only. No remote URLs, model uploads, executable user configuration or arbitrary framework flags. Only checkpoints created by the service are opened, and their hashes are checked before inference.
- Unique bearer tokens map to client identities. Tokens are configured at runtime in `ENGINE_API_KEYS` as a JSON object, never embedded in source or images. Keep token values at least 32 randomly generated ASCII characters; revoke by replacing configuration and restarting when no jobs are active. Never reassign an old client ID to a different principal without removing/reassigning its data safely.
- Jobs, result metadata and model references are owner-scoped in SQLite. A single worker claims one job at a time. The model subprocess is executed without API credentials. This is application-level protection only; native media/ML decoding is not an OS-level security sandbox. Separate instances/volumes are recommended for mutually untrusted clients until process-level isolation and tenant resource quotas are implemented.
- Use an external TLS reverse proxy with request-body limits, request timeouts, rate limiting and header normalization. The internal Uvicorn listener is plaintext. Do not expose it without that boundary. The Python client requires HTTPS except explicit loopback tests.
- Disable runtime outbound network access; network isolation is required to avoid unsolicited downloads or telemetry. Native scratch training sets `pretrained=False`, `amp=False` and `YOLO_AUTOINSTALL=false`, and turns off Ultralytics sync. Those settings alone do not prove that no external code path will attempt network access. Prove no-egress execution with a real smoke test.
- The Docker candidate runs as a non-root user. Prefer read-only root filesystem, bounded temporary storage, no host Docker socket, dropped capabilities, no-new-privileges, bounded CPU/RAM/PIDs, dedicated volume and GPU assignment where applicable. Do not mount host source or secrets.
- Queue depth, upload size, ZIP extraction limits and subprocess deadline are bounded. Storage retention, total disk quota, fair scheduling and per-client job quotas require additional operator controls. A job may leave artifacts/logs in its private data directory; inputs and extracted scratch are removed on normal completion. Abrupt shutdown can leave scratch or orphaned uploads. Data and logs must be protected by host permissions, encryption and retention policy; delete only by authorised offline administration with backups and verified references. Do not log request payloads or tokens.

## Configuration

| Variable | Required / meaning |
| --- | --- |
| `ENGINE_API_KEYS` | Required JSON object of client IDs and independent secrets. |
| `ENGINE_SOURCE_URL` | Required HTTPS corresponding-source URL for the actual deployment. |
| `ENGINE_DATA_DIR` | Persistent private directory, default `/data`. |
| `ENGINE_DEVICE` | `cpu` or zero-based CUDA index in the container, default `cpu`. No automatic CPU fallback for a requested GPU. |
| `ENGINE_MAX_UPLOAD_BYTES` | Default 536870912. |
| `ENGINE_MAX_ACTIVE` | Default 16 queued + running jobs per instance. |
| `ENGINE_TIMEOUT_SECONDS` | Default 86400 per job. |

`GET /health` means API process is alive, not that inference works. `GET /ready` reports package presence only; acceptance must execute native training and inference. The service does not include its own user-facing account portal, billing, cloud scheduler, or shared consumer identity system. The API credential is a service credential, not an end-user credential.

Before release: resolve dependency provenance, complete lock/SBOM and vulnerability scan, verify runtime image and source offer, test real CPU and GPU execution, validate interruption and retention under load, commission OS-level isolation and quota/egress policies appropriate for the intended trust model, and complete model/source licensing review.
