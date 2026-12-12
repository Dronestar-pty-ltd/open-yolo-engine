# SPDX-License-Identifier: AGPL-3.0-only
"""Native adapter tests with a fake model, real data/decoder and artifact checks.

These tests explicitly do not establish real YOLO training or detection quality.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import cv2
import numpy as np
import pytest
from engine import runtime
from examples.make_demo import make_demo

class Array:
    def __init__(self, data): self.data=data
    def cpu(self): return self
    def tolist(self): return self.data

class FakeModel:
    def __init__(self,architecture,task):
        self.architecture=architecture; self.task=task
    def train(self,**kw):
        assert self.architecture=='yolov8n.yaml' and self.task=='detect'
        assert kw['pretrained'] is False and kw['amp'] is False
        assert kw['workers']==0 and kw['device']=='cpu'
        assert Path(kw['data']).is_file()
        checkpoint=Path(kw['project'])/'best.pt'; checkpoint.parent.mkdir()
        checkpoint.write_bytes(b'fake-native-test-checkpoint')
        self.trainer=SimpleNamespace(best=checkpoint)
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
    with pytest.raises(RuntimeError,match='checksum'): runtime.inference(job,req)
    req['checkpoint_sha256']=runtime.sha256(model)
    with pytest.raises(ValueError,match='only local'): runtime.inference(job,req)
