"""Launch a pinned local vLLM in the foreground and attest its live listener and model."""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from t03_io import destination
from weights_v2 import weights

WEIGHTS = {
    "base": ("model.safetensors-00001-of-00001.safetensors", "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"),
    "t02": ("model.safetensors", "136c557466d8f2bfc50e8f758df4b9366f956e6f243ad576f93db60c8944e75e"),
}
SERVED = "qwen3.5-2b"
ENGINE = re.compile(r"\(EngineCore[^)]*?\bpid=(\d+)\).*?Initializing a V1 LLM engine \(v([^)]*)\).*?\bmodel=(['\"])(.*?)\3")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def listener_inodes(port):
    found = set()
    for filename in ("tcp", "tcp6"):
        path = Path("/proc/net", filename)
        if not path.is_file() and filename == "tcp6":
            continue
        for line in path.read_text().splitlines()[1:]:
            cols = line.split()
            if cols[3] == "0A" and int(cols[1].split(":")[-1],16) == port:
                found.add(cols[9])
    return found


def require_free(port):
    if sys.platform.startswith("linux") and listener_inodes(port):
        raise RuntimeError(f"port {port} already has a listener")
    with socket.socket() as sock:
        # A completed connection in TIME_WAIT can remain after the verified listener exits.
        # Do not use SO_REUSEPORT. listen() must also succeed before declaring this port free.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)


def listener_pids(port, pgid):
    sockets = listener_inodes(port)
    if not sockets:
        raise RuntimeError(f"no listener on {port}")
    by_inode = {inode:set() for inode in sockets}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fds = (proc/"fd").iterdir()
            for fd in fds:
                try:
                    target = os.readlink(fd)
                except (FileNotFoundError, PermissionError):
                    continue
                if target.startswith("socket:[") and target[8:-1] in by_inode:
                    by_inode[target[8:-1]].add(int(proc.name))
        except (FileNotFoundError, PermissionError):
            continue
    if any(not pids for pids in by_inode.values()):
        raise RuntimeError("listener owner is not visible")
    pids = sorted(set().union(*by_inode.values()))
    if any(os.getpgid(p) != pgid for p in pids):
        raise RuntimeError(f"foreign listener on port {port}: {pids}")
    return pids


def process_start(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]


def parse_engine(log):
    clean = re.sub(r"\x1b\[[0-9;]*m","",log)
    identities = {(int(p), v, path) for p,v,_,path in ENGINE.findall(clean)}
    if len(identities) != 1:
        raise RuntimeError(f"expected one EngineCore model identity, found {len(identities)}")
    return identities.pop()


def attest(manifest, expected_identity, port, expected_hash=None):
    if manifest["identity"] != expected_identity or manifest["port"] != port:
        raise RuntimeError("run configuration differs from service manifest")
    expected_hash = WEIGHTS[expected_identity][1] if expected_identity in WEIGHTS else expected_hash
    if not expected_hash or manifest["weight"]["sha256"] != expected_hash or manifest["vllm_version"] != "0.32.0":
        raise RuntimeError("unrecognized manifest weight hash")
    pid = manifest["server_pid"]
    if process_start(pid) != manifest["server_start_ticks"] or os.getpgid(pid) != pid:
        raise RuntimeError("service process has changed")
    if process_start(manifest["engine_pid"]) != manifest["engine_start_ticks"]:
        raise RuntimeError("engine process has changed")
    return listener_pids(port, pid)


def describe_file(path):
    return {"path":str(path), "bytes":path.stat().st_size, "sha256":sha(path)} if path.is_file() else None


def compiler_environment(cuda, python, previous_path):
    cuda_bin = cuda / "bin"
    python_bin = Path(python).parent
    path = os.pathsep.join((str(cuda_bin), str(python_bin), previous_path))
    for name, expected in (("nvcc", cuda_bin / "nvcc"), ("ninja", python_bin / "ninja")):
        actual = shutil.which(name, path=path)
        if not actual or Path(actual).resolve() != expected.resolve():
            raise RuntimeError(f"registered compiler helper unavailable: {expected}")
    return {"CUDA_HOME": str(cuda), "PATH": path}


def launch(args):
    if sys.platform != "linux":
        raise RuntimeError("live attestation requires Linux /proc")
    require_free(args.port)
    model, out = args.model_path, args.out
    if not model.is_absolute() or not out.is_absolute():
        raise ValueError("model and service output paths must be absolute")
    model = model.resolve(strict=True)
    out = destination(out)
    expected = WEIGHTS[args.identity][1] if args.identity in WEIGHTS else args.weight_sha256
    if args.weight_sha256 and args.weight_sha256 != expected:
        raise ValueError("expected weight hash conflicts with the frozen identity")
    weight = weights(model)
    if not expected or weight["sha256"] != expected:
        raise ValueError("checkpoint hash does not match the requested identity")
    from phase1a_preflight import native_parser_gate
    native_parser_gate()
    out.mkdir(mode=0o700)
    logpath = out/"vllm.log"
    cache = out.parent/"vllm-cache"
    cache.mkdir(exist_ok=True,mode=0o700)
    env = {**os.environ, "TZ":"Asia/Shanghai", "VLLM_CACHE_ROOT":str(cache/"vllm"),
           "TORCHINDUCTOR_CACHE_DIR":str(cache/"inductor"), "TRITON_CACHE_DIR":str(cache/"triton"),
           "FLASHINFER_WORKSPACE_BASE":str(cache/"flashinfer"), "XDG_CACHE_HOME":str(cache),
           "TMPDIR":str(cache), "TORCH_HOME":str(cache/"torch"), "CUDA_CACHE_PATH":str(cache/"cuda"),
           "HF_HUB_OFFLINE":"1", "PYTHONDONTWRITEBYTECODE":"1"}
    cuda = Path("/usr/local/cuda-13.0")
    if not (cuda/"bin/nvcc").is_file():
        raise RuntimeError("registered system CUDA 13.0 nvcc is missing")
    env.update(compiler_environment(cuda, sys.executable, env.get("PATH", "")))
    argv = [str(Path(sys.executable).parent/"vllm"), "serve", str(model),
            "--host", "127.0.0.1", "--port", str(args.port), "--served-model-name", SERVED,
            "--max-model-len", "32768", "--gpu-memory-utilization","0.85","--language-model-only",
            "--generation-config","vllm","--enable-auto-tool-choice","--tool-call-parser","qwen3_coder","--enable-log-requests",
            "--default-chat-template-kwargs",'{"enable_thinking":false}']
    started = now()
    stop = False
    def stopping(signum, frame):
        nonlocal stop
        stop = True
    old = {s:signal.signal(s,stopping) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        with logpath.open("x", buffering=1) as log:
            child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                timeout = time.monotonic()+args.timeout
                while not stop:
                    if child.poll() is not None:
                        raise RuntimeError(f"server exited {child.returncode}; see {logpath}")
                    if time.monotonic() >= timeout:
                        raise TimeoutError(f"service readiness timed out; see {logpath}")
                    if listener_inodes(args.port):
                        owners = listener_pids(args.port,child.pid)
                        try:
                            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                            with opener.open(f"http://127.0.0.1:{args.port}/v1/models",timeout=2) as resp:
                                data = json.load(resp)
                        except OSError:
                            time.sleep(1)
                            continue
                        if SERVED not in [r["id"] for r in data["data"]]:
                            raise RuntimeError("wrong served model alias")
                        break
                    time.sleep(1)
                if stop:
                    return
                engine_pid, version, loaded = parse_engine(logpath.read_text(errors="replace"))
                actual = Path(loaded).resolve(strict=True)
                if actual != model:
                    raise RuntimeError(f"EngineCore loaded {actual}, requested {model}")
                weight = weights(actual)
                if weight["sha256"] != expected:
                    raise RuntimeError(f"weight hash mismatch: {weight['sha256']}")
                manifest = dict(identity=args.identity,port=args.port,server_pid=child.pid,server_pgid=child.pid,
                                server_start_ticks=process_start(child.pid),engine_pid=engine_pid,
                                engine_start_ticks=process_start(engine_pid),listener_pids=owners,model_path=str(actual),
                                weight=weight,config={n:describe_file(actual/n) for n in
                                ("chat_template.jinja","tokenizer_config.json","tokenizer.json","generation_config.json")},
                                argv=argv,vllm_version=version,started=started,ready=now(),log=str(logpath),
                                launcher_sha256=sha(__file__),cache_root=str(cache))
                attest(manifest,args.identity,args.port,expected)
                with (out/"server_manifest.json").open("x") as f:
                    json.dump(manifest,f,indent=2)
                print(f"READY {out/'server_manifest.json'}", flush=True)
                while not stop:
                    if child.poll() is not None:
                        raise RuntimeError(f"server exited {child.returncode}")
                    time.sleep(1)
            finally:
                # Popen refers to our unreaped child. No lookup by port/name and no signal to another PID.
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=15)
    finally:
        for s,handler in old.items():
            signal.signal(s,handler)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity",choices=["base","t02","strict","data","rft"],required=True)
    parser.add_argument("--model-path",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--timeout",type=int,default=1200)
    parser.add_argument("--weight-sha256",help="required for strict, data and rft")
    launch(parser.parse_args())

