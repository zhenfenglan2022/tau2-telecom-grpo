"""Phase 1A only. Exercise the exact native Qwen vLLM parser before a formal run."""
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import distribution,version
from pathlib import Path
from xml.etree import ElementTree

from t03_io import ARTIFACTS,BASE,ROOT,sha


def visible_devices(dev_root=Path("/dev")):
    if sys.platform!="linux" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("","-1"):
        raise RuntimeError("native parser preflight requires a visible Linux GPU allocation")
    nodes=sorted(p.name for p in dev_root.glob("nvidia[0-9]*") if p.name[6:].isdigit())
    command=["nvidia-smi","--query-gpu=index,uuid,name","--format=csv,noheader,nounits"]
    try:
        output=subprocess.run(command,capture_output=True,text=True,timeout=15,check=True).stdout
    except (OSError,subprocess.SubprocessError) as exc:
        raise RuntimeError(f"nvidia-smi could not confirm an assigned GPU; device nodes={nodes}") from exc
    rows=[[s.strip() for s in row] for row in csv.reader(output.splitlines()) if row]
    if not rows or any(len(r)!=3 or not r[0].isdigit() or not r[1].startswith("GPU-") or not r[2] for r in rows):
        raise RuntimeError(f"no assigned GPU was reported by nvidia-smi; device nodes={nodes}")
    # NVML can legitimately expose a UUID whose device node uses a host index
    # different from its visible ordinal, or comes from a runtime-managed mount.
    return dict(nvidia_smi=[dict(index=int(i),uuid=u,name=n) for i,u,n in rows],numbered_nodes=nodes)


def native_parser_gate():
    devices=visible_devices()
    if version("vllm")!="0.32.0":
        raise ValueError("expected vLLM 0.32.0")
    folder=ARTIFACTS/"stage1a"/"phase1a-preflight"
    folder.mkdir(parents=True,exist_ok=True)
    test=ROOT/"tests/test_train_path.py"
    dist=distribution("vllm")
    inputs=[Path(__file__),test,ROOT/"scripts/rollout.py",BASE/"tokenizer.json",BASE/"chat_template.jinja"]
    inputs.extend(Path(dist.locate_file("vllm/"+p)) for p in ("tool_parsers/qwen3_engine_tool_parser.py","parser/qwen3.py","parser/engine/adapters.py"))
    fingerprint=hashlib.sha256(("".join(sha(p) for p in inputs)+json.dumps(devices,sort_keys=True)).encode()).hexdigest()
    with (folder/"parser.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        proof=folder/"native_parser.json"
        junit=folder/"native_parser.xml"
        if proof.exists() and junit.exists():
            previous=json.loads(proof.read_bytes())
            if previous.get("passed_fingerprint")==fingerprint and previous.get("junit_sha256")==sha(junit):
                return
        test_id=str(test)+"::test_real_parser_agrees_with_the_stub"
        env={**os.environ,"TAU2_TOKENIZER_DIR":str(BASE),"PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1","PYTHONDONTWRITEBYTECODE":"1",
             "LITELLM_LOCAL_MODEL_COST_MAP":"True","HF_HUB_OFFLINE":"1","TMPDIR":str(folder)}
        cmd=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","--basetemp",str(folder/"tmp"),
             "--junitxml",str(junit),test_id]
        with (folder/"native_parser.log").open("w") as f:
            subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        cases=ElementTree.parse(junit).findall(".//testcase")
        if len(cases)!=1 or any(cases[0].find(k) is not None for k in ("skipped","failure","error")):
            raise RuntimeError("native parser startup test did not run successfully")
        tmp=proof.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(passed_fingerprint=fingerprint,vllm=version("vllm"),test=test_id,
                                      devices=devices,junit_sha256=sha(junit)),indent=2))
        os.replace(tmp,proof)


if __name__=="__main__":
    native_parser_gate()

