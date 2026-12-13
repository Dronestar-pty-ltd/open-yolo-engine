# SPDX-License-Identifier: AGPL-3.0-only
"""Native adapter tests with a fake model, real data/decoder and artifact checks.

These tests explicitly do not establish real YOLO training or detection quality.
"""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import json
import sys
import zipfile
import cv2
import numpy as np
import pytest
from engine import runtime
from engine.contracts import Predict
from examples.make_demo import make_demo

class Array:
    def __init__(self, data): self.data=data
    def cpu(self): return self
    def tolist(self): return self.data

class FakeModel:
    def __init__(self,architecture,task):
        self.architecture=architecture; self.task=task
        self.names={0: "rectangle"}
    def add_callback(self, event, callback):
        if event == "on_model_save":
            self.on_save = callback
    def train(self,**kw):
        assert self.architecture=='yolov8n.yaml' and self.task=='detect'
        assert kw['pretrained'] is False and kw['amp'] is False
        assert kw['workers']==0 and kw['device']=='cpu'
        assert Path(kw['data']).is_file()
        checkpoint=Path(kw['project'])/'best.pt'; checkpoint.parent.mkdir()
        checkpoint.write_bytes(b'fake-native-test-checkpoint')
        last = checkpoint.with_name("last.pt")
        last.write_bytes(b"fake-final-checkpoint")
        self.trainer=SimpleNamespace(best=checkpoint, last=last, epoch=0, tloss=.3, metrics={"map": .5},
                                     train_loader=SimpleNamespace(dataset=list(range(8))),
                                     label_loss_items=lambda loss: {"train/box_loss": loss})
        self.on_save(self.trainer)
        return SimpleNamespace(results_dict={'metric':np.float32(.5),'bad':float('nan')})
    def predict(self,source,**kw):
        h,w=source.shape[:2]
        assert kw['conf']==0 and self.task=='detect'
        return [SimpleNamespace(orig_shape=(h,w),names={0:'rectangle'},boxes=SimpleNamespace(xyxy=Array([[10,20,30,40]]),conf=Array([.9]),cls=Array([0])))]

def test_training_native_arguments_and_metadata(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'init_backend',lambda:(FakeModel,'cpu'))
    ds,_=make_demo(tmp_path/'demo'); job=tmp_path/'job'; job.mkdir(); (job/'input.zip').write_bytes(ds.read_bytes())
    result=runtime.training(job,{'job_id':'a'*32,'config':{'classes':['rectangle'],'epochs':1,'image_size':64,'batch':2}})
    assert result['model_id']=='a'*32 and result['model_sha256']==runtime.sha256(job/'model.pt')
    assert result['metrics']=={'metric':.5} and result['initialization']=='scratch'
    assert result["epochs_completed"] == 1 and result["last_epoch_metrics"]["train/box_loss"] == .3
    assert result["last_sha256"] == runtime.sha256(job / "last.pt")
    assert result['dataset_summary']['val']['images']==4

@pytest.mark.parametrize('kind',['image','video'])
def test_real_media_decode_and_result_serialization(tmp_path,monkeypatch,kind):
    monkeypatch.setattr(runtime,'init_backend',lambda:(FakeModel,'cpu'))
    _,img=make_demo(tmp_path/'demo'); job=tmp_path/'job'; job.mkdir()
    model=tmp_path/'checkpoint.pt'; model.write_bytes(b'fake-native-test-checkpoint')
    if kind=='image': (job/'input.media').write_bytes(img.read_bytes())
    else:
        video=tmp_path/'v.avi'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),5,(96,96))
        assert writer.isOpened()
        for _ in range(7): writer.write(cv2.imread(str(img)))
        writer.release(); (job/'input.media').write_bytes(video.read_bytes())
    req={'checkpoint':str(model),'checkpoint_sha256':runtime.sha256(model),'config':{'model_id':'a'*32,'media_type':kind,'confidence':0.0,'frame_stride':2,'max_frames':3}}
    result=runtime.inference(job,req)
    frames=[json.loads(x) for x in (job/'predictions.jsonl').read_text().splitlines()]
    assert len(frames)==(1 if kind=='image' else 3)
    assert result['truncated'] is (kind=='video')
    assert frames[0]['image_width']==96 and frames[0]['detections'][0]['bbox']=={'x':10.0,'y':20.0,'width':20.0,'height':20.0}
    assert result['predictions_sha256']==runtime.sha256(job/'predictions.jsonl')
    if kind=='video': assert [f['timestamp_ms'] for f in frames]==[0,400,800]

def test_bad_checkpoint_and_nonvideo_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(runtime,'init_backend',lambda:(FakeModel,'cpu'))
    job=tmp_path/'job'; job.mkdir(); model=tmp_path/'checkpoint.pt'; model.write_bytes(b'x')
    (job/'input.media').write_text('#EXTM3U\nhttps://example.org/stream')
    req={'checkpoint':str(model),'checkpoint_sha256':'0'*64,'config':{'model_id':'a'*32,'media_type':'video'}}
    with pytest.raises(runtime.JobError,match='checksum') as failure:
        runtime.inference(job,req)
    assert failure.value.code == runtime.Failure.CHECKPOINT_INTEGRITY
    req['checkpoint_sha256']=runtime.sha256(model)
    with pytest.raises(ValueError,match='only local'): runtime.inference(job,req)


def test_presentation_timestamp_duplicate_and_fallback():
    assert runtime.video_timestamp(120.0, 25, 2, 120.0) == (120.0, "container_pts")
    for broken in (0, -1, 110, float("nan"), float("inf")):
        assert runtime.video_timestamp(broken, 25, 5, 120.0) == (200.0, "nominal_frame_rate")
    assert runtime.video_timestamp(0, 25, 5, 240.0) == (240.0, "nominal_frame_rate")
    with pytest.raises(runtime.JobError) as rejected:
        runtime.video_timestamp(float("nan"), 0, 5, 120.0)
    assert rejected.value.code == runtime.Failure.MEDIA


def test_confined_label_scan_keeps_order_and_upstream_call_signature(monkeypatch):
    ultralytics = ModuleType("ultralytics")
    data = ModuleType("ultralytics.data")
    data.dataset = SimpleNamespace(ThreadPool=None)
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    monkeypatch.setitem(sys.modules, "ultralytics.data", data)
    runtime.configure_confined_label_scans()
    with data.dataset.ThreadPool(2) as pool:
        assert list(pool.imap(func=abs, iterable=[-3, -1, -2])) == [3, 1, 2]

def test_tiled_coordinates_and_class_aware_reconciliation(monkeypatch):
    def predict(model, tile, cfg, device, index, timestamp):
        origin = int(tile[0, 0, 0])
        detections = [{"class_id": 0, "confidence": .9 - origin/1000,
                       "bbox": {"x": 90-origin, "y": 30, "width": 18, "height": 20}}]
        if origin:
            detections.append({"class_id": 1, "confidence": .6,
                               "bbox": {"x": 90-origin, "y": 30, "width": 18, "height": 20}})
        return {"detections": detections}
    monkeypatch.setattr(runtime, "frame_result", predict)
    frame = np.zeros((128, 200, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(200)
    cfg = Predict(model_id="a"*32, tile_size=128, tile_overlap=56)
    result = runtime.tiled_frame(None, frame, cfg, "cpu", 5)
    assert (result["image_width"], result["image_height"], result["tiles_processed"]) == (200, 128, 2)
    assert result["frame_index"] == 5
    assert [(d["class_id"], d["bbox"]["x"]) for d in result["detections"]] == [(0, 90), (1, 90)]

def test_image_batch_order_names_and_frame_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "init_backend", lambda: (FakeModel, "cpu"))
    _, image = make_demo(tmp_path / "demo")
    job = tmp_path / "job"
    job.mkdir()
    with zipfile.ZipFile(job / "input.media", "w") as archive:
        archive.write(image, "z.png")
        archive.write(image, "a.png")
    model = tmp_path / "model.pt"
    model.write_bytes(b"synthetic fixture")
    result = runtime.inference(job, {"checkpoint": str(model), "checkpoint_sha256": runtime.sha256(model),
                                   "config": {"model_id": "a"*32, "media_type": "images", "max_frames": 1,
                                              "confidence": 0.0}})
    frame = json.loads((job / "predictions.jsonl").read_text())
    assert result["truncated"] and result["frames_processed"] == 1
    assert frame["frame_index"] == 0 and frame["image_name"] == "z.png"
