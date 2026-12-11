"""Authenticated-by-process loopback access and request-ID-bound effective sampling evidence."""
import json
import re
import time
import urllib.request
from pathlib import Path
from threading import Lock
from serve_eval_v2 import SERVED, attest


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("vLLM loopback redirects are not permitted")


class LocalService:
    def __init__(self,manifest,identity,weight_sha,out):
        self.manifest=json.loads(Path(manifest).read_bytes())
        self.identity,self.expected,self.out=identity,weight_sha,Path(out)
        self.port=self.manifest["port"]
        self.attest()
        from phase1a_preflight import native_parser_gate
        native_parser_gate()
        self.lock=Lock()
        self.probed=False

    def attest(self):
        attest(self.manifest,self.identity,self.port,self.expected)

    def post(self, kind, body, expected):
        if kind not in ("completions","chat/completions") or body["model"]!=SERVED:
            raise ValueError("unexpected vLLM route or alias")
        if not self.probed:
            with self.lock:
                if not self.probed:
                    raw=self._send(kind,body)
                    self.verify_probe(body,raw,expected)
                    self.probed=True
                    return raw
        return self._send(kind,body)

    def _send(self,kind,body):
        req=urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/{kind}",data=json.dumps(body).encode(),
                                   headers={"Content-Type":"application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(req,timeout=240) as r:
            return json.load(r)

    def verify_probe(self,body,raw,expected):
        rid=raw["id"]
        if not rid:
            raise ValueError("probe lacks response ID")
        log=Path(self.manifest["log"])
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            with log.open(errors="replace") as f:
                for line in f:
                    if rid not in line or "SamplingParams(" not in line:
                        continue
                    values=dict(re.findall(r"\b(\w+)=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\b",line))
                    if all(k in values and float(values[k]) in (v if isinstance(v,tuple) else (v,)) for k,v in expected.items()):
                        (self.out/"first_request.json").write_text(json.dumps(dict(request=body,response_id=rid,choice=raw["choices"][0],
                                      vllm_sampling_params=line.strip(),expected=expected,weight=self.manifest["weight"]),indent=2))
                        return
            time.sleep(.15)
        raise RuntimeError(f"no matching effective SamplingParams for response {rid}")

