"""Verify listener and TIME_WAIT behavior using the T03 launcher and local disposable sockets."""
import errno
import socket
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from serve_eval_v2 import require_free


def check():
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind(("127.0.0.1",0))
        port=server.getsockname()[1]
        server.listen()
        try:
            require_free(port)
        except RuntimeError:
            pass
        else:
            raise AssertionError("active listener accepted")
        with socket.create_connection(("127.0.0.1",port)) as client, server.accept()[0] as conn:
            conn.shutdown(socket.SHUT_WR)
            assert client.recv(1)==b""
    with socket.socket() as plain:
        try:
            plain.bind(("127.0.0.1",port))
        except OSError as e:
            assert e.errno==errno.EADDRINUSE
        else:
            raise AssertionError("expected kernel TIME_WAIT was not reproduced")
    require_free(port)
    with socket.socket() as exclusive:
        exclusive.bind(("127.0.0.1",0))
        try:
            require_free(exclusive.getsockname()[1])
        except OSError as e:
            assert e.errno==errno.EADDRINUSE
        else:
            raise AssertionError("exclusive reservation accepted")
    print("Active listener and exclusively reserved port rejected. TIME_WAIT accepted with SO_REUSEADDR.")


if __name__=="__main__":
    check()

