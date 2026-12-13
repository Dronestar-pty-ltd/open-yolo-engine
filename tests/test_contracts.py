# SPDX-License-Identifier: AGPL-3.0-only
import io
import json
from pathlib import Path
import hashlib
import time
import zipfile
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from engine.app import Config,create_app
from engine.contracts import Train,Predict
from engine.dataset import materialize
from engine.provenance import write_membership
from engine.runtime import canonical, policy_metadata
from engine.store import Store
from examples.make_demo import make_demo

A="a"*40; B="b"*40
HEAD={"Authorization":"Bearer "+A}; OTHER={"Authorization":"Bearer "+B}
FIXTURE_FRAME = {"frame_index": 0, "image_width": 64, "image_height": 64, "timestamp_ms": 0, "detections": []}

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def synthetic_runner(job,cfg,stop):
    """Test double ONLY: verifies orchestration, not ML correctness."""
    req=json.loads((job/"request.json").read_text())
    if req["kind"]=="training":
        cfg = Train.model_validate(req["config"])
        members = []
        _,summary=materialize(job/"input.zip",job/"dataset",cfg.classes,membership=members)
        (job/"model.pt").write_bytes(b"test fixture not a real model")
        (job/"last.pt").write_bytes(b"final test fixture")
        model_sha, data_sha = digest(job/"model.pt"), digest(job/"input.zip")
        membership_sha = write_membership(job, {"model_sha256": model_sha, "dataset_sha256": data_sha,
                                                 "classes": cfg.classes}, members, None)
        result = {"schema_version": "1", "model_id": req["job_id"], "model_sha256": model_sha,
                  "last_sha256": digest(job/"last.pt"), "membership_sha256": membership_sha,
                  "dataset_sha256": data_sha, "dataset_summary": summary, "classes": cfg.classes,
                  "architecture": cfg.architecture, "initialization": "scratch", "task": "object_detection",
                  "training_config": cfg.model_dump(), "device": "cpu", "weights_export_enabled": False,
                  "metrics": {"fixture": .5}, "epochs_completed": 1}
    else:
        assert digest(Path(req["checkpoint"]))==req["checkpoint_sha256"]
        cfg = Predict.model_validate(req["config"])
        (job/"predictions.jsonl").write_text(json.dumps(FIXTURE_FRAME) + "\n")
        result = {"schema_version": "1", "model_id": cfg.model_id, "model_sha256": req["checkpoint_sha256"],
                  "media_type": cfg.media_type, "frames_processed": 1, "truncated": False, "device": "cpu",
                  "predictions_format": "jsonl", "timestamp_basis": "nominal_frame_rate",
                  "predictions_sha256": digest(job/"predictions.jsonl"),
                  "detection_sequence_sha256": hashlib.sha256(canonical([64, 64, []]) + b"\n").hexdigest(),
                  **policy_metadata(cfg, cfg.confidence)}
    (job/"result.json").write_text(json.dumps(result))

@pytest.fixture
def data(tmp_path): return make_demo(tmp_path/"demo")

@pytest.fixture
def cfg(tmp_path): return Config(tmp_path/"state",{"client_a":A,"client_b":B},"https://example.org/source/revision",max_upload=1024*1024)

def send_train(c,data,headers=HEAD,**kw):
    config={"classes":["rectangle"],"epochs":1,"image_size":64,"batch":2,**kw}
    return c.post("/v1/training/jobs",headers=headers,data={"config":json.dumps(config)},files={"dataset":("dataset.zip",data[0].read_bytes())})

def wait(c,j,headers=HEAD):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        row=c.get(f"/v1/jobs/{j}",headers=headers).json()
        if row["status"] in ("failed","succeeded","cancelled"): return row
        time.sleep(.05)
    pytest.fail("job did not finish")


def test_result_version_marker_alone_cannot_publish(cfg, data):
    def malformed(job, *_):
        (job / "result.json").write_text('{"schema_version":"1"}')

    with TestClient(create_app(cfg, malformed)) as client:
        job = send_train(client, data).json()["id"]
        assert wait(client, job)["status"] == "failed"
        assert client.get(f"/v1/jobs/{job}/result", headers=HEAD).status_code == 409
        assert client.get("/v1/models", headers=HEAD).json() == []


def test_readiness_retries_one_transient_probe_timeout(cfg, monkeypatch):
    from engine import app as engine_app

    calls = []
    monkeypatch.setattr(engine_app.importlib.util, "find_spec", lambda _: object())

    def allocate(arguments, **options):
        calls.append(options["timeout"])
        if len(calls) == 1:
            raise engine_app.subprocess.TimeoutExpired(arguments, options["timeout"])
        return engine_app.subprocess.CompletedProcess(arguments, 0)

    monkeypatch.setattr(engine_app.subprocess, "run", allocate)
    with TestClient(create_app(cfg, synthetic_runner)) as client:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            ready = client.get("/ready")
            if ready.status_code == 200:
                break
            time.sleep(.03)
        assert ready.status_code == 200
        assert ready.json()["device_available"] is True
        assert ready.json()["native_execution_verified"] is False
        assert calls == [45, 45]

def test_full_api_path(cfg,data):
    with TestClient(create_app(cfg,synthetic_runner)) as c:
        assert c.get("/health").status_code==200
        assert c.get("/source").json()["license"]=="AGPL-3.0-only"
        assert c.get("/v1/models").status_code==401
        assert c.get("/v1/capabilities",headers=HEAD).json()["initialization"]==["scratch"]
        r=send_train(c,data); assert r.status_code==202,r.text
        j=r.json()["id"]; assert wait(c,j)["status"]=="succeeded"
        result=c.get(f"/v1/jobs/{j}/result",headers=HEAD).json()
        assert result["model_id"]==j
        assert c.get(f"/v1/models/{j}",headers=OTHER).status_code==404
        assert c.get(f"/v1/jobs/{j}/result",headers=OTHER).status_code==404
        assert c.get("/v1/models",headers=OTHER).json()==[]
        assert len(c.get("/v1/models",headers=HEAD).json())==1
        p={"model_id":j,"media_type":"image"}
        args=dict(data={"config":json.dumps(p)},files={"media":("img.png",data[1].read_bytes())})
        assert c.post("/v1/inference/jobs",headers=OTHER,**args).status_code==404
        r=c.post("/v1/inference/jobs",headers=HEAD,**args); assert r.status_code==202,r.text
        inf=r.json()["id"]; assert wait(c,inf)["status"]=="succeeded"
        assert json.loads(c.get(f"/v1/jobs/{inf}/predictions",headers=HEAD).text)["frame_index"]==0
        assert c.get(f"/v1/jobs/{inf}/predictions?format=json",headers=HEAD).json() == [FIXTURE_FRAME]
        assert c.get(f"/v1/jobs/{inf}/predictions",headers=OTHER).status_code==404
        assert c.get(f"/v1/jobs/{j}/predictions",headers=HEAD).status_code==404
        assert c.get(f"/v1/models/{j}/weights",headers=HEAD).status_code==404
    assert not (cfg.root/"jobs"/j/"input.zip").exists()
    assert not (cfg.root/"jobs"/inf/"input.media").exists()
    # Persistent model catalogue is available after restart.
    with TestClient(create_app(cfg,synthetic_runner)) as c:
        assert c.get(f"/v1/models/{j}",headers=HEAD).status_code==200

def test_pretrained_and_untrusted_args_rejected(cfg,data):
    with TestClient(create_app(cfg,synthetic_runner)) as c:
        assert send_train(c,data,initialization="pretrained").status_code==422
        assert send_train(c,data,weights="https://example.org/model.pt").status_code==422
        assert send_train(c,data,architecture="yolov8n.pt").status_code==422
        assert send_train(c,data,classes=["x","x"]).status_code==422
        assert send_train(c,data,headers=OTHER,epochs=0).status_code==422
        assert send_train(c,data,headers={}).status_code==401
        assert c.post("/v1/training/jobs",headers=HEAD,data={"config":"{}"},files={"dataset":("x",b"x"*(cfg.max_upload+200000))}).status_code==413
        assert c.get("/v1/models",headers=HEAD).json()==[]

@pytest.mark.parametrize("path",["../escape","/etc/passwd","images/train/../bad.png","data.yaml","images/train/x.pt","images/train/a/b.jpg"])
def test_bad_archives(tmp_path,path):
    z=tmp_path/"bad.zip"
    with zipfile.ZipFile(z,"w") as f: f.writestr(path,b"bad")
    with pytest.raises(ValueError): materialize(z,tmp_path/"out",["shape"])
    assert not (tmp_path/"escape").exists()

def test_good_archive(tmp_path,data):
    yaml,summary=materialize(data[0],tmp_path/"out",["rectangle"])
    assert yaml.exists() and summary["train"]["images"]==8 and summary["val"]["images"]==4

def test_coco_conversion_preserves_coordinates_and_keeps_test_separate(tmp_path, data):
    archive = tmp_path / "coco.zip"
    box = [12, 20, 24, 20]
    with zipfile.ZipFile(archive, "w") as z:
        for index, split in enumerate(("train", "val", "test")):
            from PIL import Image
            name = f"{split}.png"
            image = Image.open(data[1]).convert("RGB")
            image.putpixel((0, 0), (index, 0, 0))
            encoded = io.BytesIO()
            image.save(encoded, format="PNG")
            z.writestr(f"images/{split}/{name}", encoded.getvalue())
            z.writestr(f"annotations/{split}.json", json.dumps({
                "categories": [{"id": 91, "name": "rectangle"}],
                "images": [{"id": 7, "file_name": name, "width": 96, "height": 96}],
                "annotations": [{"id": 42, "image_id": 7, "category_id": 91, "bbox": box}],
            }))
    dest = tmp_path / "out"
    config, summary = materialize(archive, dest, ["rectangle"], dataset_format="coco")
    assert "test: images/test" in config.read_text()
    assert summary["test"] == {"images": 1, "objects_per_class": [1], "negative_images": 0}
    for split in summary:
        values = (dest / "labels" / split / f"{split}.txt").read_text().split()
        assert list(map(float, values)) == pytest.approx([0, 24/96, 30/96, 24/96, 20/96])

def test_missing_truth_and_invalid_coords(tmp_path,data):
    for index, replacement in enumerate([None,"0 .5 .5 2 .1\n","1 .5 .5 .2 .2\n","0 nan .5 .2 .2\n"]):
        target=tmp_path/f"bad{index}.zip"
        with zipfile.ZipFile(data[0]) as original,zipfile.ZipFile(target,"w") as modified:
            for name in original.namelist():
                if name=="labels/train/train0.txt":
                    if replacement is not None: modified.writestr(name,replacement)
                else: modified.writestr(name,original.read(name))
        with pytest.raises(ValueError): materialize(target,tmp_path/f"out{index}",["rectangle"])

def test_failed_job_never_registered(cfg,data):
    def fail(*args): raise RuntimeError("private log detail")
    with TestClient(create_app(cfg,fail)) as c:
        j=send_train(c,data).json()["id"]; row=wait(c,j)
        assert row["status"]=="failed" and row["error"]=="execution_failed"
        assert c.get(f"/v1/jobs/{j}/result",headers=HEAD).status_code==409
        assert c.get("/v1/models",headers=HEAD).json()==[]

def test_interrupted_job_and_queue_limit(cfg):
    cfg.root.mkdir(); store=Store(cfg.root)
    assert store.create("a"*32,"client_a","training",1)
    assert not store.create("b"*32,"client_b","training",1)
    assert store.claim()["id"]=="a"*32
    store.recover()
    assert store.get("a"*32,"client_a")["error"]=="interrupted_execution"
    assert store.get("a"*32,"client_b") is None

def test_client_quota_and_offline_retention(cfg):
    cfg.root.mkdir()
    jobs = cfg.root / "jobs"
    jobs.mkdir()
    store = Store(cfg.root)
    model, failure, pending = ("a"*32, "b"*32, "c"*32)
    assert store.create(model, "client_a", "training", 3, max_owner_active=1)
    assert not store.create(failure, "client_a", "training", 3, max_owner_active=1)
    assert store.create(failure, "client_b", "training", 3, max_owner_active=1, key="reuse",
                        fingerprint="v1")
    assert store.claim()["id"] == model
    assert store.finish(model, "succeeded")
    assert store.claim()["id"] == failure
    assert store.finish(failure, "failed")
    assert store.create(pending, "client_b", "inference", 3)
    for identifier in (model, failure, pending):
        (jobs / identifier).mkdir()
    with pytest.raises(ValueError):
        store.mark_expired(time.time() + 1, include_models=True)
    assert store.mark_expired(time.time() + 1, include_models=False) == 1
    assert store.purge_pending(jobs) == 1
    assert not (jobs / failure).exists()
    assert store.get(failure, "client_b") is None
    assert (jobs / model).is_dir() and (jobs / pending).is_dir()
    assert store.create("d"*32, "client_b", "training", 3, key="reuse", fingerprint="v2")

def test_schema_ranges():
    with pytest.raises(ValidationError): Predict(model_id="0"*32,confidence=1.5)
    with pytest.raises(ValidationError): Train(classes=["x"],epochs="1")
    with pytest.raises(ValidationError): Train(classes=["x"],image_size=641)
    with pytest.raises(ValidationError): Predict(model_id="../../etc/passwd")
    with pytest.raises(ValidationError): Train(classes=["x"],learning_rate=.01)
    assert Train(classes=["x"],learning_rate=.01,optimizer="SGD").learning_rate == .01

def test_cancellation_and_idempotency_across_restart(cfg, data):
    from threading import Event

    entered = Event()
    def held_runner(job, config, stop):
        (job / "progress.json").write_text('{"epochs_completed":1}')
        entered.set()
        assert stop.wait(4)
        raise RuntimeError("cancelled")

    key = HEAD | {"Idempotency-Key": "synthetic-submission"}
    with TestClient(create_app(cfg, held_runner)) as c:
        running = send_train(c, data, headers=key).json()["id"]
        assert entered.wait(3)
        assert send_train(c, data, headers=key).json()["id"] == running
        assert send_train(c, data, headers=key, epochs=2).status_code == 409
        queued = send_train(c, data, headers=OTHER | {"Idempotency-Key": "synthetic-submission"}).json()["id"]
        assert queued != running
        assert c.post(f"/v1/jobs/{queued}/cancel", headers=HEAD).status_code == 404
        assert c.post(f"/v1/jobs/{queued}/cancel", headers=OTHER).json()["status"] == "cancelled"
        assert c.get(f"/v1/jobs/{running}/progress", headers=OTHER).status_code == 404
        assert c.get(f"/v1/jobs/{running}/progress", headers=HEAD).json()["progress"] == {"epochs_completed": 1}
        assert c.post(f"/v1/jobs/{running}/cancel", headers=HEAD).status_code == 200
        assert wait(c, running)["status"] == "cancelled"
        assert c.get("/v1/models", headers=HEAD).json() == []
        for job in (running, queued):
            assert not (cfg.root / "jobs" / job / "input.zip").exists()
    with TestClient(create_app(cfg, held_runner)) as c:
        assert send_train(c, data, headers=key).json()["id"] == running
        assert c.post(f"/v1/jobs/{running}/cancel", headers=HEAD).json()["status"] == "cancelled"

def test_openapi_source_offer(cfg):
    with TestClient(create_app(cfg,synthetic_runner)) as c:
        r=c.get('/source')
        assert r.headers['link']==f'<{cfg.source_url}>; rel="source"'
        schema=c.get('/openapi.json').json()
        assert schema['components']['securitySchemes']['bearerAuth']['scheme']=='bearer'
        assert schema['paths']['/v1/training/jobs']['post']['security']==[{'bearerAuth':[]}]
        assert c.get('/ready').json()['native_execution_verified'] is False

def test_client_over_real_loopback(cfg,data):
    import socket
    import threading
    import uvicorn
    from client.open_yolo_client import Client
    sock=socket.socket(); sock.bind(('127.0.0.1',0)); sock.listen()
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(create_app(cfg,synthetic_runner),log_level='error',access_log=False))
    thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True); thread.start()
    try:
        deadline=time.monotonic()+5
        while not server.started and time.monotonic()<deadline: time.sleep(.05)
        assert server.started
        url=f'http://127.0.0.1:{port}'
        with pytest.raises(ValueError): Client(url,A)
        with Client(url,A,allow_local_http=True) as c:
            assert c.capabilities()['tasks']==['object_detection']
            assert c.source()['license']=='AGPL-3.0-only'
            j=c.train(data[0],classes=['rectangle'],epochs=1,image_size=64,batch=2)
            model=c.wait(j['id'],timeout=5,poll=.05)
            assert c.model(model['model_id'])==model
            j=c.infer(data[1],model_id=model['model_id'])
            c.wait(j['id'],timeout=5,poll=.05)
            assert list(c.predictions(j['id']))==[FIXTURE_FRAME]
        with Client(url,B,allow_local_http=True) as c: assert c.models()==[]
    finally:
        server.should_exit=True; thread.join(10); sock.close()
        assert not thread.is_alive()

def test_client_retries_reads_after_connection_loss_only(monkeypatch):
    import httpx
    from client.open_yolo_client import Client

    attempts = []
    with Client("https://example.org", A) as client:
        def request(method, path, **kwargs):
            attempts.append(method)
            if attempts == ["GET", "GET"]:
                req = httpx.Request(method, "https://example.org" + path)
                return httpx.Response(200, request=req, json={"status": "queued"})
            raise httpx.RemoteProtocolError("lost connection")
        monkeypatch.setattr(client.http, "request", request)
        assert client.status("a"*32) == {"status": "queued"}
        with pytest.raises(httpx.RemoteProtocolError):
            client.cancel("a"*32)
        assert attempts == ["GET", "GET", "POST"]

def test_missing_backend_fails_closed(cfg,data):
    import importlib.util
    if importlib.util.find_spec('ultralytics') is not None: pytest.skip('exercise only when real dependency is unavailable')
    with TestClient(create_app(cfg)) as c:
        assert c.get('/ready').status_code==503
        j=send_train(c,data).json()['id']
        row=wait(c,j)
        assert row['status']=='failed' and c.get('/v1/models',headers=HEAD).json()==[]
        assert row["error"] == "runtime_unavailable"
        log=(cfg.root/'jobs'/j/'execution.log').read_text()
        assert 'ModuleNotFoundError' in log and 'ultralytics' in log
