# SPDX-License-Identifier: MIT
"""HTTP-only client. No imports from the server or from any model framework."""
import json
from pathlib import Path
import time
import httpx

class JobFailed(RuntimeError):
    pass

class Client:
    def __init__(self, base_url: str, token: str, *, timeout=120, allow_local_http=False):
        url = httpx.URL(base_url)
        if url.username or url.password or url.query or url.fragment or not url.host:
            raise ValueError("base URL must identify a service, without embedded credentials")
        if url.scheme != "https" and not (allow_local_http and url.scheme == "http" and url.host in {"localhost","127.0.0.1","::1"}):
            raise ValueError("HTTPS required except explicitly authorised loopback testing")
        self.http = httpx.Client(base_url=base_url.rstrip("/"),headers={"Authorization":f"Bearer {token}"},timeout=timeout,follow_redirects=False,trust_env=False)

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def close(self): self.http.close()
    def _json(self,method,path,**kw):
        r = self.http.request(method,path,**kw); r.raise_for_status(); return r.json()
    def capabilities(self): return self._json("GET","/v1/capabilities")
    def source(self): return self._json("GET","/source")
    def train(self,dataset,**config):
        with Path(dataset).open("rb") as f:
            return self._json("POST","/v1/training/jobs",data={"config":json.dumps(config)},files={"dataset":("dataset.zip",f,"application/zip")})
    def infer(self,media,**config):
        with Path(media).open("rb") as f:
            return self._json("POST","/v1/inference/jobs",data={"config":json.dumps(config)},files={"media":("input",f,"application/octet-stream")})
    def status(self,job_id): return self._json("GET",f"/v1/jobs/{job_id}")
    def result(self,job_id): return self._json("GET",f"/v1/jobs/{job_id}/result")
    def models(self): return self._json("GET","/v1/models")
    def model(self,model_id): return self._json("GET",f"/v1/models/{model_id}")
    def wait(self,job_id,*,timeout=86400,poll=2):
        if timeout <= 0 or poll <= 0: raise ValueError("positive polling bounds required")
        deadline=time.monotonic()+timeout
        while True:
            row=self.status(job_id)
            if row["status"]=="succeeded": return self.result(job_id)
            if row["status"]=="failed": raise JobFailed(row.get("error") or "execution_failed")
            remaining=deadline-time.monotonic()
            if remaining<=0: raise TimeoutError("job still pending; use the same job ID to resume polling")
            time.sleep(min(poll,remaining))
    def predictions(self,job_id):
        with self.http.stream("GET",f"/v1/jobs/{job_id}/predictions") as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line: yield json.loads(line)
