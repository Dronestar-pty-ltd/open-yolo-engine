# SPDX-License-Identifier: AGPL-3.0-only
"""Run only against an explicitly disposable local engine with the real backend."""
import os
from pathlib import Path
import sys
import tempfile
import cv2
import httpx
from examples.make_demo import make_demo
from client.open_yolo_client import Client

def main():
    url=os.environ.get("SMOKE_URL","http://127.0.0.1:8080")
    assert httpx.URL(url).host in {"127.0.0.1","localhost","::1"}, "smoke is loopback only"
    key=os.environ["SMOKE_TOKEN"]
    with tempfile.TemporaryDirectory() as tmp, Client(url,key,allow_local_http=True) as c:
        ds,img=make_demo(Path(tmp))
        j=c.train(ds,classes=["rectangle"],architecture="yolov8n",epochs=1,image_size=64,batch=2)
        trained=c.wait(j["id"],timeout=900,poll=1)
        assert len(trained["model_sha256"])==64 and trained["dataset_summary"]["train"]["images"]==8
        assert trained["metrics"], "native trainer returned no metrics"
        assert c.model(trained["model_id"])["model_id"]==trained["model_id"]
        j=c.infer(img,model_id=trained["model_id"],media_type="image",image_size=64,confidence=0.0)
        r=c.wait(j["id"],timeout=180,poll=1); frames=list(c.predictions(j["id"]))
        assert r["frames_processed"]==1 and len(frames)==1 and frames[0]["image_width"]==96
        # A random one-epoch model may correctly yield no detections. No accuracy claim.
        path=Path(tmp)/"video.avi"; im=cv2.imread(str(img)); writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),5,(96,96))
        assert writer.isOpened()
        for _ in range(6): writer.write(im)
        writer.release()
        j=c.infer(path,model_id=trained["model_id"],media_type="video",image_size=64,frame_stride=2,max_frames=3,confidence=0.0)
        r=c.wait(j["id"],timeout=180,poll=1); frames=list(c.predictions(j["id"]))
        assert r["frames_processed"]==3 and [f["frame_index"] for f in frames]==[0,2,4]
        print("REAL_NATIVE_TRAIN_IMAGE_VIDEO_SMOKE=PASS")

if __name__=="__main__": main()
