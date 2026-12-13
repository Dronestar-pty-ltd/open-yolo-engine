# SPDX-License-Identifier: AGPL-3.0-only
from contextlib import asynccontextmanager
import binascii
from dataclasses import dataclass, replace
import base64
import errno
import fcntl
import hashlib
import importlib.util
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4
from typing import Literal
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.background import BackgroundTask
from . import __version__
from .contracts import (APIError, DatasetSpec, DatasetValidationResult, Evaluate, EvaluationResult,
                        InferenceResult, JobProgress, JobState, JobView, Predict, PredictionFrame,
                        Train, TrainingResult, UploadCreate, UploadView)
from .failures import Failure, JobError
from .ingest import UploadConflict, UploadStore, materialize_staged
from .provenance import MANIFEST
from .results import validate_result
from .store import Store

ID = re.compile(r"^[0-9a-f]{32}$")
IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9._~-]{1,128}$")
JobKind = Literal["training", "inference", "evaluation", "validation"]
SUBMISSIONS = {"/v1/training/jobs": Train, "/v1/inference/jobs": Predict,
               "/v1/evaluation/jobs": Evaluate, "/v1/datasets/validation/jobs": DatasetSpec}
JOB_CONFIGS = dict(zip(("training", "inference", "evaluation", "validation"), SUBMISSIONS.values()))
CHUNK_LIMIT = 8 * 1024**2
UNAUTHORISED = {401: {"model": APIError, "description": "Missing or invalid bearer token"}}
NOT_FOUND = {404: {"model": APIError, "description": "Resource missing or belongs to another client"}}
CONFLICT = {409: {"model": APIError, "description": "Resource state or idempotency conflict"}}
UPLOAD_RESPONSES = {
    **UNAUTHORISED, **NOT_FOUND, **CONFLICT,
    202: {"model": JobView},
    411: {"model": APIError, "description": "Request requires a bounded Content-Length"},
    413: {"model": APIError, "description": "Upload exceeds the configured limit"},
    429: {"model": APIError, "description": "Active job limit reached"},
}

@dataclass(frozen=True)
class Config:
    root: Path
    keys: dict[str, str]
    source_url: str
    device: str = "cpu"
    max_upload: int = 512 * 1024**2
    max_active: int = 16
    timeout: int = 24 * 3600
    max_owner_active: int | None = None
    cpu_inference_workers: int = 0
    cpu_evaluation_workers: int = 0
    cpu_training_workers: int = 1
    max_uploads: int = 4
    telemetry_interval: float = 2
    native_memory_bytes: int = 0
    source_revision: str | None = None
    staged_bytes_per_client: int = 8 * 1024**3
    worker_sandbox: str = "dedicated"
    active_input_bytes_per_client: int = 16 * 1024**3

    @classmethod
    def from_env(cls):
        owner_limit = os.environ.get("ENGINE_MAX_ACTIVE_PER_CLIENT")
        return cls(Path(os.environ.get("ENGINE_DATA_DIR", "/data")), json.loads(os.environ["ENGINE_API_KEYS"]),
                   os.environ["ENGINE_SOURCE_URL"], os.environ.get("ENGINE_DEVICE", "cpu"),
                   int(os.environ.get("ENGINE_MAX_UPLOAD_BYTES", str(512*1024**2))),
                   int(os.environ.get("ENGINE_MAX_ACTIVE", "16")), int(os.environ.get("ENGINE_TIMEOUT_SECONDS", "86400")),
                   int(owner_limit) if owner_limit is not None else None,
                   int(os.getenv("ENGINE_CPU_INFERENCE_WORKERS", "0")), int(os.getenv("ENGINE_CPU_EVALUATION_WORKERS", "0")),
                   int(os.getenv("ENGINE_CPU_TRAINING_WORKERS", "1")), int(os.getenv("ENGINE_MAX_CONCURRENT_UPLOADS", "4")),
                   float(os.getenv("ENGINE_TELEMETRY_INTERVAL_SECONDS", "2")),
                   int(os.getenv("ENGINE_NATIVE_MEMORY_BYTES", "0")), os.getenv("ENGINE_SOURCE_REVISION"),
                   int(os.getenv("ENGINE_STAGED_BYTES_PER_CLIENT", str(8 * 1024**3))),
                   os.getenv("ENGINE_WORKER_SANDBOX", "dedicated"),
                   int(os.getenv("ENGINE_ACTIVE_INPUT_BYTES_PER_CLIENT", str(16 * 1024**3))))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def clean_job(job, *, discard_result=False):
    files = ["input.zip", "input.media", "result.tmp", "progress.tmp", "failure.tmp", "failure.json"]
    if discard_result:
        files.extend(["model.pt", "last.pt", "result.json", "predictions.jsonl", "tile-manifest.jsonl", MANIFEST])
    for name in files:
        (job / name).unlink(missing_ok=True)
    for name in ("dataset", "derived", "runs", "ultralytics-config", ".cache", ".config", "tmp"):
        shutil.rmtree(job / name, ignore_errors=True)

class JobStop:
    def __init__(self, shutdown, store, row):
        self.shutdown = shutdown
        self.store = store
        self.row = row
        self.next_heartbeat = time.monotonic() + 5

    def is_set(self):
        return self.shutdown.is_set() or self._cancelled()

    def wait(self, seconds):
        if self.shutdown.wait(seconds):
            return True
        now = time.monotonic()
        if now >= self.next_heartbeat:
            self.store.heartbeat(self.row["id"])
            self.next_heartbeat = now + 5
        return self._cancelled()

    def _cancelled(self):
        return self.store.get(self.row["id"], self.row["owner"])["status"] == "cancelling"

def run_native(job, cfg, stop):
    # Do not expose API credentials or caller environment to the model runtime.
    scratch = job / "tmp"
    scratch.mkdir(mode=0o700, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(job), "ENGINE_DEVICE": cfg.device,
           "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "YOLO_AUTOINSTALL": "false",
           "YOLO_OFFLINE": "true", "PYTHONUNBUFFERED": "1",
           "ENGINE_TELEMETRY_INTERVAL_SECONDS": str(cfg.telemetry_interval),
           "ENGINE_NATIVE_MEMORY_BYTES": str(cfg.native_memory_bytes), "ENGINE_PARENT_PID": str(os.getpid()),
           "ENGINE_WORKER_SANDBOX": cfg.worker_sandbox, "TMPDIR": str(scratch)}
    for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if name in os.environ:
            env[name] = os.environ[name]
    with os.fdopen(os.open(job / "execution.log", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as log:
        p = subprocess.Popen([sys.executable, "-m", "engine.runtime", str(job)], env=env, cwd=job,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + cfg.timeout
        try:
            while p.poll() is None:
                if stop.wait(0.5):
                    raise JobError(Failure.INTERRUPTED, "execution interrupted")
                if time.monotonic() >= deadline:
                    raise JobError(Failure.TIMEOUT, "job exceeded execution deadline")
            if p.returncode != 0:
                try:
                    code = Failure(json.loads((job / "failure.json").read_text())["code"])
                except (OSError, ValueError, KeyError):
                    code = Failure.INTERRUPTED if p.returncode == -signal.SIGKILL else Failure.INTERNAL
                raise JobError(code, "native execution failed")
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    pass
            # The group can still contain subprocesses after its leader exits.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()

def create_app(cfg: Config, runner=run_native):
    metadata_path = Path(__file__).resolve().parents[1] / "build-provenance.json"
    build = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    embedded_revision = build.get("source_revision")
    if embedded_revision and (embedded_revision not in cfg.source_url
                              or cfg.source_revision not in {None, embedded_revision}):
        raise ValueError("configured source does not match the embedded build revision")
    if not cfg.keys or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k) or not isinstance(v,str) or not v.isascii() or len(v)<32 for k,v in cfg.keys.items()) or len(set(cfg.keys.values())) != len(cfg.keys):
        raise ValueError("configure unique client API tokens of at least 32 ASCII characters")
    if not cfg.source_url.startswith("https://") or any(c in cfg.source_url for c in "<>\r\n ") or cfg.max_upload < 1 or cfg.max_active < 1 or cfg.timeout < 1 or not (cfg.device == "cpu" or cfg.device.isdigit()):
        raise ValueError("invalid source URL, resource limits or device")
    if cfg.max_owner_active is not None and not 1 <= cfg.max_owner_active <= cfg.max_active:
        raise ValueError("per-client active limit must be within the global queue limit")
    if (not 1 <= cfg.cpu_training_workers <= 8 or not 0 <= cfg.cpu_inference_workers <= 8
            or not 0 <= cfg.cpu_evaluation_workers <= 8 or not 1 <= cfg.max_uploads <= 32
            or not 0.25 <= cfg.telemetry_interval <= 60 or cfg.native_memory_bytes < 0
            or not 1 <= cfg.staged_bytes_per_client <= 64 * 1024**3
            or not 1 <= cfg.active_input_bytes_per_client <= 128 * 1024**3
            or cfg.worker_sandbox not in {"dedicated", "landlock"}
            or (cfg.worker_sandbox == "landlock" and cfg.device != "cpu")
            or (cfg.source_revision is not None and
                (not re.fullmatch(r"[0-9a-f]{40}", cfg.source_revision) or cfg.source_revision not in cfg.source_url))):
        raise ValueError("invalid worker, resource or source configuration")
    root = cfg.root.resolve(); root.mkdir(parents=True, exist_ok=True, mode=0o700)
    jobs = root / "jobs"; jobs.mkdir(mode=0o700, exist_ok=True)
    stop = threading.Event()
    store = Store(root)
    uploads = UploadStore(store, root / "uploads", cfg.staged_bytes_per_client)
    worker_threads = []
    runtime_readiness = {"dependency_compatible": False, "device_available": False}
    active_uploads = 0
    pools = []
    default_kinds = ["training", "validation"]
    for kind, count in (("inference", cfg.cpu_inference_workers), ("evaluation", cfg.cpu_evaluation_workers)):
        if count:
            pools.extend([((kind,), "cpu")] * count)
        else:
            default_kinds.append(kind)
    pools.extend([(tuple(default_kinds), cfg.device)] * (cfg.cpu_training_workers if cfg.device == "cpu" else 1))

    def worker(index, kinds, device):
        worker_cfg = replace(cfg, device=device)
        while not stop.is_set():
            row = store.claim(kinds, attempt=uuid4().hex, worker=f"worker-{index}", device=device)
            if not row:
                stop.wait(0.2); continue
            job = jobs / row["id"]
            status, error = "succeeded", None
            try:
                request = json.loads((job / "request.json").read_text())
                runner(job, worker_cfg, JobStop(stop, store, row))
                validate_result(job, request)
            except JobError as exc:
                status, error = "failed", exc.code
            except OSError as exc:
                status, error = "failed", Failure.STORAGE if exc.errno in {errno.ENOSPC, errno.EDQUOT} else Failure.INTERNAL
            except Exception:
                status, error = "failed", Failure.INTERNAL
            clean_job(job, discard_result=status == "failed")
            if not store.finish(row["id"], status, error):
                clean_job(job, discard_result=True)
                store.finish_cancellation(row["id"])

    def start_worker(index):
        thread = threading.Thread(target=worker, args=(index, *pools[index]), daemon=True)
        thread.start()
        return thread

    def supervise():
        next_expiry = time.monotonic()
        while not stop.wait(0.5):
            for index, thread in enumerate(worker_threads):
                if thread.is_alive():
                    continue
                try:
                    for row in store.dead_worker_jobs(f"worker-{index}"):
                        clean_job(jobs / row["id"], discard_result=True)
                        if not store.finish(row["id"], "failed", Failure.INTERRUPTED):
                            store.finish_cancellation(row["id"])
                    worker_threads[index] = start_worker(index)
                except (OSError, sqlite3.Error):
                    # Keep the lane unavailable until persistent reconciliation succeeds.
                    continue
            if time.monotonic() >= next_expiry:
                try:
                    uploads.expire()
                    store.clean_retired(jobs)
                except (OSError, sqlite3.Error):
                    pass
                next_expiry = time.monotonic() + 60

    def probe_runtime():
        if importlib.util.find_spec("ultralytics") is None:
            return
        with tempfile.TemporaryDirectory() as scratch:
            env = {name: os.environ[name] for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                                                       "NVIDIA_VISIBLE_DEVICES") if name in os.environ}
            env.update(HOME=scratch, TMPDIR=scratch, YOLO_CONFIG_DIR=scratch, YOLO_AUTOINSTALL="false",
                       YOLO_OFFLINE="true", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            expression = """
import sys
import torch
import torchvision
import ultralytics
if ultralytics.__version__ != "8.3.235":
    sys.exit(4)
device = sys.argv[1]
try:
    placement = "cpu" if device == "cpu" else "cuda:" + device
    tensor = torch.ones(1, device=placement)
    assert tensor.device.type == placement.split(":")[0] and tensor.item() == 1
except Exception:
    sys.exit(5)
"""
            for _ in range(2):
                if stop.is_set():
                    return
                try:
                    probe = subprocess.run([sys.executable, "-c", expression, cfg.device], env=env, cwd=scratch,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
                except subprocess.TimeoutExpired:
                    continue
                except OSError:
                    return
                runtime_readiness.update(dependency_compatible=probe.returncode in {0, 5},
                                         device_available=probe.returncode == 0)
                return

    @asynccontextmanager
    async def lifespan(app):
        with (root/"worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            store.purge_pending(jobs)
            uploads.recover()
            for row in store.recover():
                clean_job(jobs / row["id"], discard_result=True)
                store.release_input(row["id"])
                if row["status"] == "cancelling":
                    store.finish_cancellation(row["id"])
            for path in jobs.iterdir():
                if ID.fullmatch(path.name) and path.is_dir() and not store.exists(path.name):
                    shutil.rmtree(path)
            stop.clear()
            runtime_readiness.update(dependency_compatible=False, device_available=False)
            worker_threads[:] = [start_worker(index) for index in range(len(pools))]
            supervisor = threading.Thread(target=supervise, daemon=True)
            supervisor.start()
            threading.Thread(target=probe_runtime, daemon=True).start()
            try:
                yield
            finally:
                stop.set()
                deadline = time.monotonic() + 20
                supervisor.join(timeout=max(0, deadline-time.monotonic()))
                for thread in worker_threads:
                    thread.join(timeout=max(0, deadline-time.monotonic()))
                if supervisor.is_alive() or any(thread.is_alive() for thread in worker_threads):
                    raise RuntimeError("worker did not stop cleanly")

    app = FastAPI(title="Open YOLO Engine", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        nonlocal active_uploads
        chunk_upload = request.method == "PATCH" and request.url.path.startswith("/v1/uploads/")
        uploading = chunk_upload or (request.method == "POST" and (request.url.path in SUBMISSIONS
                    or request.url.path.startswith("/v1/uploads/") and "/jobs/" in request.url.path))
        if request.url.path.startswith("/v1/"):
            value = request.headers.get("authorization", "")
            secret = value[7:] if value.startswith("Bearer ") else ""
            supplied = hashlib.sha256(secret.encode()).digest()
            owner = next((k for k,v in cfg.keys.items() if hmac.compare_digest(hashlib.sha256(v.encode()).digest(),supplied)), None)
            if owner is None:
                return JSONResponse({"detail":"unauthorized"}, status_code=401, headers={"WWW-Authenticate":"Bearer"})
            request.state.owner = owner
            if uploading:
                if request.headers.get("transfer-encoding"):
                    return JSONResponse({"detail":"chunked uploads unsupported"}, status_code=411)
                try:
                    length = int(request.headers["content-length"])
                except (KeyError, ValueError):
                    return JSONResponse({"detail":"content-length required"}, status_code=411)
                if length < 0 or length > (CHUNK_LIMIT if chunk_upload else cfg.max_upload + 128*1024):
                    return JSONResponse({"detail":"upload too large"}, status_code=413)
                if active_uploads >= cfg.max_uploads:
                    return JSONResponse({"detail":"concurrent upload limit reached"}, status_code=429)
                active_uploads += 1
        try:
            response = await call_next(request)
        finally:
            if uploading:
                active_uploads -= 1
        response.headers["Link"] = f'<{cfg.source_url}>; rel="source"'
        return response

    def row_for(job_id, owner):
        row = store.get(job_id, owner) if ID.fullmatch(job_id) else None
        if row is None or row["status"] == "purging":
            raise HTTPException(404, "not found")
        return row

    def result_for(row):
        if row["status"] != "succeeded":
            raise HTTPException(409, "job has not succeeded")
        try:
            return json.loads((jobs/row["id"]/"result.json").read_text())
        except FileNotFoundError:
            raise HTTPException(404, "result not found") from None

    def view(row):
        return {k:row[k] for k in ("id","kind","status","created","updated","error")}

    async def submit(request, kind, config, file=None, *, staged=None):
        key = request.headers.get("idempotency-key")
        if key is not None and (len(request.headers.getlist("idempotency-key")) != 1 or not IDEMPOTENCY_KEY.fullmatch(key)):
            raise HTTPException(422, "invalid idempotency key")
        try:
            model = JOB_CONFIGS[kind].model_validate_json(config)
        except ValidationError as exc:
            architecture = any(error["loc"] == ("architecture",) for error in exc.errors(include_input=False))
            raise HTTPException(422, {"code": "unsupported_architecture" if architecture else "invalid_model_configuration"})
        owner = request.state.owner; job_id = uuid4().hex; job = jobs/job_id
        payload = {"job_id":job_id,"kind":kind,"config":model.model_dump()}
        if kind in {"inference", "evaluation"}:
            source = row_for(model.model_id,owner)
            if source["kind"] != "training":
                raise HTTPException(404, "model not found")
            result = result_for(source)
            if model.classes and any(i >= len(result["classes"]) for i in model.classes):
                raise HTTPException(422, "class filter exceeds model class count")
            payload.update(checkpoint=str(jobs/model.model_id/"model.pt"), checkpoint_sha256=result["model_sha256"])
            payload["model_classes"] = result["classes"]
            if kind == "evaluation":
                if result.get("membership_sha256") is not None:
                    payload.update(membership=str(jobs/model.model_id/MANIFEST),
                                   membership_sha256=result["membership_sha256"])
        job.mkdir(mode=0o700)
        admitted = False
        try:
            size = 0
            fingerprint = hashlib.sha256()
            fingerprint_config = dict(payload["config"])
            # New default-valued fields preserve the identity of pre-upgrade requests.
            defaults = ({"tiles": None, "mixed_precision": False} if kind == "training" else
                        {"tile_limit": 64, "tile_candidate_limit": 8192, "tile_merge": "iou", "max_video_seconds": 3600}
                        if kind == "inference" else
                        {"iou": 0.7, "max_detections": 300, "classes": None, "tile_limit": 64,
                         "tile_candidate_limit": 8192, "tile_merge": "iou", "confidence_floor": 0.001,
                         "confidence_thresholds": []} if kind == "evaluation" else {})
            for field, default in defaults.items():
                if fingerprint_config.get(field) == default:
                    fingerprint_config.pop(field, None)
            fingerprint.update(json.dumps(fingerprint_config, sort_keys=True).encode() + b"\0")
            destination = job / ("input.media" if kind == "inference" else "input.zip")
            if staged is None:
                with destination.open("xb") as out:
                    while chunk := await file.read(1024*1024):
                        size += len(chunk)
                        if size > cfg.max_upload:
                            raise HTTPException(413, "upload too large")
                        out.write(chunk)
                        fingerprint.update(chunk)
            else:
                def stage_input():
                    with uploads.open_upload(owner, staged) as (stream, upload):
                        if os.fstat(stream.fileno()).st_size != upload["size"]:
                            raise UploadConflict("staged data size changed")
                        materialize_staged(stream, destination)
                        actual = hashlib.sha256()
                        with destination.open("rb") as copy:
                            while chunk := copy.read(1024**2):
                                actual.update(chunk)
                                fingerprint.update(chunk)
                        if destination.stat().st_size != upload["size"] or actual.hexdigest() != upload["sha256"]:
                            raise UploadConflict("staged data checksum changed")
                        return upload["size"]
                try:
                    size = await run_in_threadpool(stage_input)
                except LookupError:
                    raise HTTPException(404, "upload not found") from None
                except UploadConflict as exc:
                    raise HTTPException(409, str(exc)) from None
            if not size:
                raise HTTPException(422, "empty upload")
            (job/"request.json").write_text(json.dumps(payload),encoding="utf-8")
            try:
                entry = store.create(job_id, owner, kind, cfg.max_active, max_owner_active=cfg.max_owner_active,
                                     key=key, fingerprint=fingerprint.hexdigest(), model_id=payload["config"].get("model_id"),
                                     input_size=size, input_quota=cfg.active_input_bytes_per_client)
            except LookupError as exc:
                raise HTTPException(404, str(exc)) from None
            except OverflowError as exc:
                raise HTTPException(429, {"code": "storage_quota_exceeded"}) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            if entry is False:
                raise HTTPException(429,"queue full")
            admitted = entry is True
            return view(row_for(job_id if admitted else entry, owner))
        except OSError as exc:
            if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                raise HTTPException(507, {"code": "storage_quota_exceeded"}) from None
            raise
        finally:
            if file is not None:
                await file.close()
            if not admitted:
                shutil.rmtree(job,ignore_errors=True)

    @app.get("/health")
    def health():
        return {"status":"alive","version":__version__}

    @app.get("/ready")
    def ready():
        present = importlib.util.find_spec("ultralytics") is not None
        writable = os.access(jobs, os.W_OK) and shutil.disk_usage(jobs).free > 0
        worker_ready = bool(worker_threads) and all(thread.is_alive() for thread in worker_threads)
        return JSONResponse({"runtime_package_present": present, "native_execution_verified": False,
                             "api_available": True, "configured_device": cfg.device, **runtime_readiness,
                             "storage_writable": writable, "workers_ready": worker_ready},
                            status_code=200 if writable and worker_ready and runtime_readiness["device_available"] else 503)

    @app.get("/source")
    def source():
        return {"license":"AGPL-3.0-only","version":__version__,"corresponding_source":cfg.source_url,
                "revision": embedded_revision or cfg.source_revision,
                "build_provenance": build or None}

    @app.get("/v1/capabilities", responses=UNAUTHORISED)
    def capabilities():
        return {"architectures":["yolov8n","yolov8s","yolov8m","yolov8l","yolov8x"],"tasks":["object_detection"],"initialization":["scratch"],"media":["image","video","images"],"dataset_formats":["yolo","coco"],"device":cfg.device,"max_upload_bytes":cfg.max_upload,"weights_export_enabled":False,"runtime_status":"not_verified_by_this_endpoint",
                **runtime_readiness,
                "api_version": "v1", "features": ["evaluation", "dataset_validation", "training_tiles",
                "video_tiles", "job_listing", "terminal_job_deletion", "resumable_upload",
                "dataset_membership", "shared_detection_policy", "model_retirement"], "worker_slots": len(pools)}

    @app.get("/v1/resources", responses=UNAUTHORISED)
    def resources():
        return {"workers": [{"kinds": kinds, "device": device, "alive": thread.is_alive()}
                            for (kinds, device), thread in zip(pools, worker_threads)],
                "queue_limit": cfg.max_active, "client_queue_limit": cfg.max_owner_active,
                "upload_limit": cfg.max_upload, "concurrent_upload_limit": cfg.max_uploads,
                "staged_bytes_per_client": cfg.staged_bytes_per_client, "chunk_limit": CHUNK_LIMIT,
                "active_input_bytes_per_client": cfg.active_input_bytes_per_client,
                "worker_sandbox": cfg.worker_sandbox}

    @app.post("/v1/training/jobs",status_code=202,responses=UPLOAD_RESPONSES)
    async def train(request:Request,config:str=Form(...),dataset:UploadFile=File(...),
                    idempotency_key: str | None = Header(default=None)):
        return await submit(request,"training",config,dataset)

    @app.post("/v1/inference/jobs",status_code=202,responses=UPLOAD_RESPONSES)
    async def predict(request:Request,config:str=Form(...),media:UploadFile=File(...),
                      idempotency_key: str | None = Header(default=None)):
        return await submit(request,"inference",config,media)

    @app.post("/v1/evaluation/jobs", status_code=202, responses=UPLOAD_RESPONSES)
    async def evaluate(request: Request, config: str = Form(...), dataset: UploadFile = File(...),
                       idempotency_key: str | None = Header(default=None)):
        return await submit(request, "evaluation", config, dataset)

    @app.post("/v1/datasets/validation/jobs", status_code=202, responses=UPLOAD_RESPONSES)
    async def validate_dataset(request: Request, config: str = Form(...), dataset: UploadFile = File(...),
                               idempotency_key: str | None = Header(default=None)):
        return await submit(request, "validation", config, dataset)

    def upload_operation(request, operation, identifier=None, *args):
        if identifier is not None and not ID.fullmatch(identifier):
            raise HTTPException(404, "upload not found")
        params = (request.state.owner,) if identifier is None else (request.state.owner, identifier)
        try:
            return operation(*params, *args)
        except LookupError:
            raise HTTPException(404, "upload not found") from None
        except UploadConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except OSError as exc:
            if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                raise HTTPException(507, {"code": "storage_quota_exceeded"}) from None
            raise

    @app.post("/v1/uploads", status_code=201, response_model=UploadView, responses={**UNAUTHORISED, **CONFLICT})
    def start_upload(request: Request, config: UploadCreate):
        return upload_operation(request, uploads.create, None, config.size, config.sha256)

    @app.get("/v1/uploads/{upload_id}", response_model=UploadView, responses={**UNAUTHORISED, **NOT_FOUND})
    def upload_status(request: Request, upload_id: str):
        return upload_operation(request, uploads.get, upload_id)

    @app.patch("/v1/uploads/{upload_id}", response_model=UploadView, responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT})
    async def upload_chunk(request: Request, upload_id: str, upload_offset: int = Header(ge=0),
                           upload_sha256: str = Header(pattern=r"^[0-9a-f]{64}$")):
        await run_in_threadpool(upload_operation, request, uploads.get, upload_id)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > CHUNK_LIMIT:
                raise HTTPException(413, "chunk exceeds 8 MiB")
        if not body:
            raise HTTPException(422, "chunk is empty")
        return await run_in_threadpool(upload_operation, request, uploads.append, upload_id,
                                       upload_offset, upload_sha256, body)

    @app.post("/v1/uploads/{upload_id}/complete", response_model=UploadView,
              responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT})
    def complete_upload(request: Request, upload_id: str):
        return upload_operation(request, uploads.complete, upload_id)

    @app.delete("/v1/uploads/{upload_id}", status_code=204, responses={**UNAUTHORISED, **NOT_FOUND})
    def delete_upload(request: Request, upload_id: str):
        upload_operation(request, uploads.delete, upload_id)

    @app.post("/v1/uploads/{upload_id}/jobs/{kind}", status_code=202, responses=UPLOAD_RESPONSES)
    async def submit_uploaded(request: Request, upload_id: str,
                              kind: Literal["training", "evaluation", "validation"],
                              config: DatasetSpec | Train | Evaluate,
                              idempotency_key: str | None = Header(default=None)):
        if not ID.fullmatch(upload_id):
            raise HTTPException(404, "upload not found")
        return await submit(request, kind, config.model_dump_json(exclude_unset=True), staged=upload_id)

    @app.get("/v1/jobs", responses=UNAUTHORISED)
    def list_jobs(request: Request, kind: JobKind | None = None, status: JobState | None = None,
                  limit: int = Query(50, ge=1, le=200), cursor: str | None = Query(None, max_length=128)):
        before = None
        if cursor:
            try:
                boundary = json.loads(base64.b64decode(cursor.encode(), altchars=b"-_", validate=True))
                if (not isinstance(boundary, list) or len(boundary) != 2
                        or type(boundary[0]) not in {float, int} or not 0 < boundary[0] < 1e12
                        or not isinstance(boundary[1], str) or not ID.fullmatch(boundary[1])):
                    raise ValueError("invalid cursor fields")
                before = boundary
            except (ValueError, binascii.Error) as exc:
                raise HTTPException(422, "invalid job cursor") from exc
        rows = store.list_jobs(request.state.owner, kind, status, before, limit + 1)
        page = rows[:limit]
        next_cursor = None
        if len(rows) > limit:
            next_cursor = base64.urlsafe_b64encode(json.dumps([page[-1]["created"], page[-1]["id"]]).encode()).decode()
        return {"jobs": [view(row) for row in page], "next_cursor": next_cursor}

    @app.get("/v1/jobs/{job_id}", responses={**UNAUTHORISED, **NOT_FOUND, 200: {"model": JobView}})
    def status(request:Request,job_id:str):
        return view(row_for(job_id,request.state.owner))

    @app.get("/v1/jobs/{job_id}/progress", responses={**UNAUTHORISED, **NOT_FOUND, 200: {"model": JobProgress}})
    def progress(request: Request, job_id: str):
        row = row_for(job_id, request.state.owner)
        try:
            snapshot = json.loads((jobs / job_id / "progress.json").read_text())
        except FileNotFoundError:
            snapshot = None
        stage = {"succeeded": "completed", "running": "initialising_model"}.get(row["status"], row["status"])
        if row["status"] == "running" and snapshot:
            stage = snapshot.get("stage", stage)
        stale = bool(snapshot and snapshot.get("timestamp") is not None
                     and row["status"] == "running" and time.time() - snapshot["timestamp"] > 3 * cfg.telemetry_interval)
        return {"id": job_id, "status": row["status"], "progress": snapshot, "stage": stage, "stale": stale}

    @app.get("/v1/jobs/{job_id}/resources", responses={**UNAUTHORISED, **NOT_FOUND})
    def job_resources(request: Request, job_id: str):
        row = row_for(job_id, request.state.owner)
        attempt = store.attempt(job_id)
        usage = result_for(row).get("resource_usage") if row["status"] == "succeeded" else None
        try:
            live = json.loads((jobs / job_id / "progress.json").read_text()).get("resources")
        except FileNotFoundError:
            live = None
        return {"id": job_id, "attempt": attempt, "usage": usage or live,
                "heartbeat_stale": bool(attempt and attempt["ended"] is None and time.time() - attempt["heartbeat"] > 15)}

    @app.delete("/v1/jobs/{job_id}", status_code=204, responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT})
    def delete_job(request: Request, job_id: str):
        owner = request.state.owner
        row_for(job_id, owner)
        if not store.mark_deleted(job_id, owner):
            raise HTTPException(409, "job is ineligible for online deletion")
        store.purge_pending(jobs, job_id)

    @app.post("/v1/jobs/{job_id}/cancel",
              responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT, 200: {"model": JobView}})
    def cancel(request: Request, job_id: str):
        owner = request.state.owner
        row_for(job_id, owner)
        before = store.request_cancellation(job_id, owner)
        if before == "queued":
            clean_job(jobs / job_id, discard_result=True)
            store.finish_cancellation(job_id)
        elif before in {"succeeded", "failed"}:
            raise HTTPException(409, "job already completed")
        return view(row_for(job_id, owner))

    @app.get("/v1/jobs/{job_id}/result", responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT,
        200: {"model": TrainingResult | InferenceResult | EvaluationResult | DatasetValidationResult}})
    def result(request:Request,job_id:str):
        return result_for(row_for(job_id,request.state.owner))

    @app.get("/v1/jobs/{job_id}/predictions", responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT, 200: {
        "model": list[PredictionFrame],
        "content": {"application/x-ndjson": {"schema": {"type": "string"},
                                             "description": "One PredictionFrame JSON object per line"}},
    }})
    def predictions(request:Request,job_id:str,format: Literal["ndjson", "json"] = "ndjson"):
        row = row_for(job_id,request.state.owner)
        if row["kind"] != "inference":
            raise HTTPException(404,"predictions not found")
        result_for(row)
        path = jobs / job_id / "predictions.jsonl"
        try:
            source = path.open("rb")
        except FileNotFoundError:
            raise HTTPException(404, "predictions not found") from None
        if format == "json":
            def records():
                yield b"["
                delimiter = b""
                for line in source:
                    yield delimiter + line.rstrip(b"\n")
                    delimiter = b","
                yield b"]"
            return StreamingResponse(records(), media_type="application/json", background=BackgroundTask(source.close))
        return StreamingResponse(source, media_type="application/x-ndjson",
                                 headers={"Content-Disposition": 'attachment; filename="predictions.jsonl"'},
                                 background=BackgroundTask(source.close))

    @app.get("/v1/models", responses={**UNAUTHORISED, 200: {"model": list[TrainingResult]}})
    def models(request:Request):
        return [result_for(r) for r in store.list_models(request.state.owner)]

    @app.get("/v1/models/{model_id}",
             responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT, 200: {"model": TrainingResult}})
    def model_info(request:Request,model_id:str):
        row = row_for(model_id,request.state.owner)
        if row["kind"] != "training" or store.retired(model_id):
            raise HTTPException(404,"model not found")
        return result_for(row)

    @app.delete("/v1/models/{model_id}", status_code=204, responses={**UNAUTHORISED, **NOT_FOUND, **CONFLICT})
    def delete_model(request: Request, model_id: str):
        if not ID.fullmatch(model_id):
            raise HTTPException(404, "model not found")
        try:
            retired = store.retire_model(model_id, request.state.owner)
        except LookupError:
            raise HTTPException(404, "model not found") from None
        if not retired:
            raise HTTPException(409, "model has active jobs")
        store.clean_retired(jobs, model_id)
    # Document bearer authentication for generated OpenAPI consumers. The middleware
    # authenticates before request-body processing, including multipart uploads.
    original_openapi = app.openapi
    def openapi():
        schema = original_openapi()
        schema.setdefault("components",{}).setdefault("securitySchemes",{})["bearerAuth"] = {"type":"http","scheme":"bearer"}
        for path, methods in schema["paths"].items():
            if path.startswith("/v1/"):
                for op in methods.values():
                    if isinstance(op,dict): op["security"] = [{"bearerAuth":[]}]
        for path, contract in SUBMISSIONS.items():
            schema["paths"][path]["post"]["x-config-json-schema"] = contract.model_json_schema()
        return schema
    app.openapi = openapi
    return app

def factory():
    return create_app(Config.from_env())
