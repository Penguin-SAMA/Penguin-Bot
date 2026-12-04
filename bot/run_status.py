"""Non-secret status handoff between main.py and the deploy launcher."""

from __future__ import annotations

import errno
import json
import os
import socket
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

STATUS_ENV = "PENGUIN_BOT_RUN_STATUS_PATH"
STATUS_RELATIVE_PATH = Path("data/run_status.json")
STATUS_LAUNCH_ID_ENV = "PENGUIN_BOT_RUN_LAUNCH_ID"


@dataclass(frozen=True)
class RunStatus:
    pid: int
    host: str
    port: int
    onebot_connected: bool


def _process_identity(pid: int) -> str | None:
    """Return a birth token where available, to reject recycled PIDs."""
    if not 0 < pid <= 0x7FFFFFFF:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        handle = kernel.OpenProcess(0x1000 | 0x100000, False, pid)  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        if not handle:
            return None
        try:
            if kernel.WaitForSingleObject(handle, 0) != 0x102:  # WAIT_TIMEOUT: still running
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            return f"{times[0].dwHighDateTime}:{times[0].dwLowDateTime}"
        finally:
            kernel.CloseHandle(handle)
    if Path("/proc/self/stat").is_file():
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return None if fields[0] == "Z" else fields[19]
        except (OSError, ValueError, IndexError):
            return None
    try:
        os.kill(pid, 0)
    except OSError as exc:
        if exc.errno != errno.EPERM:
            return None
    return "alive"


def write_status(path: str | Path, *, host: str, port: int, onebot_connected: bool) -> None:
    """Publish a snapshot for the current process. The caller chooses whether to enable it."""
    path = Path(path)
    pid = os.getpid()
    payload = {
        "pid": pid, "host": host, "port": port, "onebot_connected": onebot_connected,
        "process_identity": _process_identity(pid),
    }
    if launch_id := os.environ.get(STATUS_LAUNCH_ID_ENV):
        payload["launch_id"] = launch_id
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            json.dump(payload, handle)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def connect_host(host: str) -> str:
    return {"0.0.0.0": "127.0.0.1", "::": "::1", "": "localhost"}.get(host, host)


def _windows_listener_owned(pid: int, family: int, address: str, port: int) -> bool:
    import ctypes
    from ctypes import wintypes

    get_table = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    get_table.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
        wintypes.ULONG, ctypes.c_int, wintypes.ULONG,
    ]
    get_table.restype = wintypes.DWORD
    size = wintypes.DWORD()
    buf = None
    for _ in range(3):  # table can grow between sizing and reading it
        code = get_table(buf, ctypes.byref(size), False, family, 3, 0)  # TCP_TABLE_OWNER_PID_LISTENER
        if code == 0:
            break
        if code != 122:  # ERROR_INSUFFICIENT_BUFFER
            return False
        buf = ctypes.create_string_buffer(size.value)
    else:
        return False
    # MIB_TCPROW_OWNER_PID or MIB_TCP6ROW_OWNER_PID; both tables start with a DWORD row count.
    row_size, address_offset, port_offset, pid_offset = (24, 4, 8, 20) if family == socket.AF_INET else (56, 0, 20, 52)
    packed = socket.inet_pton(family, address.split("%", 1)[0])
    wildcard = bytes(len(packed))
    for i in range(struct.unpack_from("=I", buf)[0]):
        base = 4 + i * row_size
        local = buf[base + address_offset:base + address_offset + len(packed)]
        if (local in (packed, wildcard) and struct.unpack_from("!H", buf, base + port_offset)[0] == port
                and struct.unpack_from("=I", buf, base + pid_offset)[0] == pid):
            return True
    return False


def _linux_listener_owned(pid: int, family: int, address: str, port: int) -> bool:
    directory = Path(f"/proc/{pid}/fd")
    sockets = set()
    for fd in directory.iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            sockets.add(target[8:-1])
    packed = socket.inet_pton(family, address.split("%", 1)[0])
    # procfs writes each native-endian DWORD as hex, including IPv6.
    address_hex = "".join(f"{word:08X}" for word in struct.unpack(f"={len(packed) // 4}I", packed))
    wildcard = "0" * len(address_hex)
    name = "tcp6" if family == socket.AF_INET6 else "tcp"
    for line in Path(f"/proc/{pid}/net/{name}").read_text().splitlines()[1:]:
        fields = line.split()
        local, local_port = fields[1].split(":")
        if fields[3] == "0A" and fields[9] in sockets and local in (address_hex, wildcard) and int(local_port, 16) == port:
            return True
    return False


def _listener_owned(pid: int, family: int, address: str, port: int) -> bool:
    if os.name == "nt":
        return _windows_listener_owned(pid, family, address, port)
    if Path("/proc/self/stat").is_file():
        return _linux_listener_owned(pid, family, address, port)
    return True  # fallback where no portable local listener owner table is available


def read_status(
    path: str | Path, *, expected_pid: int | None = None, expected_host: str | None = None,
    expected_port: int = 0, expected_launch_id: str | None = None,
) -> RunStatus | None:
    """Return a current live snapshot, or None for absent, stale or incompatible data."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        pid, host, port, connected = (data[key] for key in ("pid", "host", "port", "onebot_connected"))
        if type(pid) is not int or type(port) is not int or type(connected) is not bool or not isinstance(host, str):
            return None
        if not 0 < port <= 65535 or (expected_port and port != expected_port):
            return None
        if expected_pid is not None and pid != expected_pid:
            return None
        if expected_launch_id is not None and data.get("launch_id") != expected_launch_id:
            return None
        birth = _process_identity(pid)
        if birth is None or birth != data.get("process_identity"):
            return None
        if expected_host is not None and host != expected_host:
            # main may publish the numeric bound address, even when configured with a hostname.
            actual = {item[4][0] for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
            expected = {item[4][0] for item in socket.getaddrinfo(expected_host, port, type=socket.SOCK_STREAM)}
            if not actual & expected:
                return None
        # Check ownership before connecting, so the status check does not send an
        # incomplete handshake to a WebSocket listener or mistake an unrelated server for it.
        for family, kind, proto, _, addr in socket.getaddrinfo(connect_host(host), port, type=socket.SOCK_STREAM):
            try:
                if not _listener_owned(pid, family, addr[0], port):
                    continue
                if os.name == "nt" or Path("/proc/self/stat").is_file():
                    return RunStatus(pid, host, port, connected)
                with socket.socket(family, kind, proto) as sock:
                    sock.settimeout(0.25)
                    sock.connect(addr)
                return RunStatus(pid, host, port, connected)
            except OSError:
                continue
        return None
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return None
