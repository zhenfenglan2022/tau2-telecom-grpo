"""Exercise Linux listener ownership on a disposable ephemeral port, with no GPU or vLLM process."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import serve_stoploss as serve


@pytest.mark.skipif(not sys.platform.startswith("linux"),reason="Linux /proc listener ownership")
def test_listener_belongs_to_spawned_group_and_bound_port_refuses_before_launch(tmp_path):
    code=("import socket,time; s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); "
          "print(s.getsockname()[1],flush=True); time.sleep(90)")
    child=subprocess.Popen([sys.executable,"-IB","-c",code],stdout=subprocess.PIPE,text=True,start_new_session=True)
    try:
        port=int(child.stdout.readline())
        assert serve.listener_pids(port,child.pid)==[child.pid]
        with pytest.raises(RuntimeError,match="foreign listener"):
            serve.listener_pids(port,os.getpgrp())
        args=SimpleNamespace(port=port,model_path=tmp_path/"nonexistent",out=tmp_path/"untouched")
        with pytest.raises(RuntimeError,match="already"):
            serve.launch(args)
        assert child.poll() is None and not args.out.exists()
        meta={"identity":"base","port":port,"weight":{"sha256":serve.WEIGHTS["base"][1]},"server_pid":child.pid,
              "server_start_ticks":serve.process_start(child.pid),"engine_pid":child.pid,
              "engine_start_ticks":serve.process_start(child.pid)}
        assert serve.attest(meta,"base",port)==[child.pid]
        with pytest.raises(RuntimeError):
            serve.attest({**meta,"server_start_ticks":"0"},"base",port)
        with pytest.raises(RuntimeError):
            serve.attest(meta,"t02",port)
    finally:
        child.terminate()
        child.wait(timeout=5)
    assert not serve.listener_inodes(port)

