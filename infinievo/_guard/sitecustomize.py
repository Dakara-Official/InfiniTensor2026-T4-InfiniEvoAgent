# InfiniEvoAgent v5.0 Rule-1 network guard (loaded via PYTHONPATH as sitecustomize in subprocesses).
# Blocks non-loopback connects and optionally blocks a specific local port for isolated tool workers.
import os as _os
import socket as _socket

_PORT = int(_os.environ.get("INFINIEVO_BLOCK_PORT", _os.environ.get("REPOPILOT_BLOCK_PORT", "0")) or 0)
_LOOP = ("127.0.0.1", "::1", "localhost")
_orig_connect = _socket.socket.connect
_orig_connect_ex = _socket.socket.connect_ex


def _check(sock, addr):
    if sock.family in (_socket.AF_INET, _socket.AF_INET6) and isinstance(addr, tuple):
        host, port = addr[0], addr[1]
        if host not in _LOOP or (_PORT and port == _PORT):
            raise PermissionError("InfiniEvoAgent Rule-1 guard: non-loopback network access disabled (%r)" % (addr,))


def _connect(self, addr):
    _check(self, addr)
    return _orig_connect(self, addr)


def _connect_ex(self, addr):
    _check(self, addr)
    return _orig_connect_ex(self, addr)


_socket.socket.connect = _connect
_socket.socket.connect_ex = _connect_ex
