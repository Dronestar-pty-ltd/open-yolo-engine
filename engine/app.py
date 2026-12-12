# SPDX-License-Identifier: AGPL-3.0-only
from contextlib import asynccontextmanager
from dataclasses import dataclass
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
import subprocess
import sys
import threading
import time
from uuid import uuid4
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from . import __version__
from .contracts import Predict, Train
from .store import Store

ID = re.compile(r"^[0-9a-f]{32}$")

@dataclass(frozen=True)
class Config:
    root: Path
    keys: dict[str, str]
    source_url: str
    device: str = "cpu"
    max_upload: int = 512 * 1024**2
    max_active: int = 16
    timeout: int = 24 * 3600

    @classmethod
    def from_env(cls):
        return cls(Path(os.environ.get("ENGINE_DATA_DIR", "/data")), json.loads(os.environ["ENGINE_API_KEYS"]),
                   os.environ["ENGINE_SOURCE_URL"], os.environ.get("ENGINE_DEVICE", "cpu"),
                   int(os.environ.get("ENGINE_MAX_UPLOAD_BYTES", str(512*1024**2))),
                   int(os.environ.get("ENGINE_MAX_ACTIVE", "16")), int(os.environ.get("ENGINE_TIMEOUT_SECONDS", "86400")))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run_native(job, cfg, stop):
    # Do not expose API credentials or caller environment to the model runtime.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(job), "ENGINE_DEVICE": cfg.device,
           "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "YOLO_AUTOINSTALL": "false", "PYTHONUNBUFFERED": "1"}
    for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if name in os.environ:
            env[name] = os.environ[name]
    with (job / "execution.log").open("xb") as log:
        p = subprocess.Popen([sys.executable, "-m", "engine.runtime", str(job)], env=env, cwd=job,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + cfg.timeout
        try:
            while p.poll() is None:
                if stop.wait(0.5) or time.monotonic() >= deadline:
                    raise TimeoutError("interrupted or deadline exceeded")
            if p.returncode != 0:
                raise RuntimeError("native execution failed")
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL); p.wait()

def create_app(cfg: Config, runner=run_native):
    if not cfg.keys or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k) or not isinstance(v,str) or not v.isascii() or len(v)<32 for k,v in cfg.keys.items()) or len(set(cfg.keys.values())) != len(cfg.keys):
        raise ValueError("configure unique client API tokens of at least 32 ASCII characters")
    if not cfg.source_url.startswith("https://") or any(c in cfg.source_url for c in "<>\r\n ") or cfg.max_upload < 1 or cfg.max_active < 1 or cfg.timeout < 1 or not (cfg.device == "cpu" or cfg.device.isdigit()):
        raise ValueError("invalid source URL, resource limits or device")
    root = cfg.root.resolve(); root.mkdir(parents=True, exist_ok=True, mode=0o700)
    jobs = root / "jobs"; jobs.mkdir(mode=0o700, exist_ok=True)
    stop = threading.Event()
    store = Store(root)

    def worker():
        while not stop.is_set():
            row = store.claim()
            if not row:
                stop.wait(0.2); continue
            job = jobs / row["id"]
            try:
                runner(job, cfg, stop)
                result = json.loads((job / "result.json").read_text())
                if result.get("schema_version") != "1":
                    raise ValueError("invalid result schema")
                if row["kind"] == "training":
                    if result.get("model_id") != row["id"] or not (job/"model.pt").stat().st_size or result.get("model_sha256") != digest(job/"model.pt"):
                        raise ValueError("invalid model artifact")
                elif not (job/"predictions.jsonl").stat().st_size or result.get("predictions_sha256") != digest(job/"predictions.jsonl"):
                    raise ValueError("invalid prediction artifact")
                store.finish(row["id"], "succeeded")
            except Exception:
                store.finish(row["id"], "failed", "execution_failed")
            finally:
                # User data remain private; discard inputs and scratch after each attempt.
                for name in ("input.zip", "input.media"):
                    (job/name).unlink(missing_ok=True)
                for name in ("dataset", "runs", "ultralytics-config"):
                    shutil.rmtree(job/name, ignore_errors=True)

    @asynccontextmanager
    async def lifespan(app):
        with (root/"worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            store.recover(); stop.clear()
            thread = threading.Thread(target=worker, daemon=True); thread.start()
            try:
                yield
            finally:
                stop.set(); thread.join(timeout=20)
                if thread.is_alive():
                    raise RuntimeError("worker did not stop cleanly")

    app = FastAPI(title="Open YOLO Engine", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if request.url.path.startswith("/v1/"):
            value = request.headers.get("authorization", "")
            secret = value[7:] if value.startswith("Bearer ") else ""
            supplied = hashlib.sha256(secret.encode()).digest()
            owner = next((k for k,v in cfg.keys.items() if hmac.compare_digest(hashlib.sha256(v.encode()).digest(),supplied)), None)
            if owner is None:
                return JSONResponse({"detail":"unauthorized"}, status_code=401, headers={"WWW-Authenticate":"Bearer"})
            request.state.owner = owner
            if request.method == "POST":
                if request.headers.get("transfer-encoding"):
                    return JSONResponse({"detail":"chunked uploads unsupported"}, status_code=411)
                try:
                    length = int(request.headers["content-length"])
                except (KeyError, ValueError):
                    return JSONResponse({"detail":"content-length required"}, status_code=411)
                if length < 0 or length > cfg.max_upload + 128*1024:
                    return JSONResponse({"detail":"upload too large"}, status_code=413)
        response = await call_next(request)
        response.headers["Link"] = f'<{cfg.source_url}>; rel="source"'
        return response

    def row_for(job_id, owner):
        row = store.get(job_id, owner) if ID.fullmatch(job_id) else None
        if row is None:
            raise HTTPException(404, "not found")
        return row

    def result_for(row):
        if row["status"] != "succeeded":
            raise HTTPException(409, "job has not succeeded")
        return json.loads((jobs/row["id"]/"result.json").read_text())

    def view(row):
        return {k:row[k] for k in ("id","kind","status","created","updated","error")}

    async def submit(request, kind, config, file):
        try:
            model = (Train if kind == "training" else Predict).model_validate_json(config)
        except ValidationError:
            raise HTTPException(422, "invalid job configuration")
        owner = request.state.owner; job_id = uuid4().hex; job = jobs/job_id
        payload = {"job_id":job_id,"kind":kind,"config":model.model_dump()}
        if kind == "inference":
            source = row_for(model.model_id,owner)
            if source["kind"] != "training":
                raise HTTPException(404, "model not found")
            result = result_for(source)
            payload.update(checkpoint=str(jobs/model.model_id/"model.pt"), checkpoint_sha256=result["model_sha256"])
        job.mkdir(mode=0o700)
        admitted = False
        try:
            size = 0
            with (job/("input.zip" if kind=="training" else "input.media")).open("xb") as out:
                while chunk := await file.read(1024*1024):
                    size += len(chunk)
                    if size > cfg.max_upload:
                        raise HTTPException(413, "upload too large")
                    out.write(chunk)
            if not size:
                raise HTTPException(422, "empty upload")
            (job/"request.json").write_text(json.dumps(payload),encoding="utf-8")
            admitted = store.create(job_id,owner,kind,cfg.max_active)
            if not admitted:
                raise HTTPException(429,"queue full")
            return view(row_for(job_id,owner))
        finally:
            await file.close()
            if not admitted:
                shutil.rmtree(job,ignore_errors=True)

    @app.get("/health")
    def health():
        return {"status":"alive","version":__version__}

    @app.get("/ready")
    def ready():
        present = importlib.util.find_spec("ultralytics") is not None
        return JSONResponse({"runtime_package_present":present,"native_execution_verified":False},status_code=200 if present else 503)

    @app.get("/source")
    def source():
        return {"license":"AGPL-3.0-only","version":__version__,"corresponding_source":cfg.source_url}

    @app.get("/v1/capabilities")
    def capabilities():
        return {"architectures":["yolov8n","yolov8s","yolov8m","yolov8l","yolov8x"],"tasks":["object_detection"],"initialization":["scratch"],"media":["image","video"],"device":cfg.device,"max_upload_bytes":cfg.max_upload,"weights_export_enabled":False,"runtime_status":"not_verified_by_this_endpoint"}

    @app.post("/v1/training/jobs",status_code=202)
    async def train(request:Request,config:str=Form(...),dataset:UploadFile=File(...)):
        return await submit(request,"training",config,dataset)

    @app.post("/v1/inference/jobs",status_code=202)
    async def predict(request:Request,config:str=Form(...),media:UploadFile=File(...)):
        return await submit(request,"inference",config,media)

    @app.get("/v1/jobs/{job_id}")
    def status(request:Request,job_id:str):
        return view(row_for(job_id,request.state.owner))

    @app.get("/v1/jobs/{job_id}/result")
    def result(request:Request,job_id:str):
        return result_for(row_for(job_id,request.state.owner))

    @app.get("/v1/jobs/{job_id}/predictions")
    def predictions(request:Request,job_id:str):
        row = row_for(job_id,request.state.owner)
        if row["kind"] != "inference":
            raise HTTPException(404,"predictions not found")
        result_for(row)
        return FileResponse(jobs/job_id/"predictions.jsonl",media_type="application/x-ndjson",filename="predictions.jsonl")

    @app.get("/v1/models")
    def models(request:Request):
        return [result_for(r) for r in store.list_models(request.state.owner)]

    @app.get("/v1/models/{model_id}")
    def model_info(request:Request,model_id:str):
        row = row_for(model_id,request.state.owner)
        if row["kind"] != "training":
            raise HTTPException(404,"model not found")
        return result_for(row)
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
        for path, contract in (("/v1/training/jobs",Train),("/v1/inference/jobs",Predict)):
            schema["paths"][path]["post"]["x-config-json-schema"] = contract.model_json_schema()
        return schema
    app.openapi = openapi
    return app

def factory():
    return create_app(Config.from_env())
