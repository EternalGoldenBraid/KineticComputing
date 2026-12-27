"""Numbers-only telemetry between the app and a separate sensing panel (WP7.23, `kinetic-tui`).

One TCP socket on localhost, JSON lines. The app (server) sends `{"telemetry": {...}, "reply": "..."}` at about 10 Hz; a client sends
`{"cmd": "cameras 0,1"}` lines, which the app runs through the same command table as the `:` line. No frames, no images: the payload is
what `inp.telemetry()` returns (fps, detection share, confidence, brightness, dominant camera, mapping state)."""

import json
import queue
import socket
import threading

PORT = 7077


class TelemetryServer:
    def __init__(self, port: int = PORT, fallback: bool = False):
        """`fallback`: when the port is taken (another Kinetic app), bind a free one; the real port is `.port`."""
        try:
            self._srv = socket.create_server(("127.0.0.1", port))
        except OSError:
            if not fallback:
                raise
            self._srv = socket.create_server(("127.0.0.1", 0))
        self.port = self._srv.getsockname()[1]
        self._clients, self._lock, self._cmds, self._stop = [], threading.Lock(), queue.Queue(), False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._stop:
            try:
                c, _ = self._srv.accept()
            except OSError:
                return
            with self._lock:
                self._clients.append(c)
            threading.Thread(target=self._read, args=(c,), daemon=True).start()

    def _read(self, c):
        # publish() puts a short send timeout on the shared socket, so recv must survive timeouts (a makefile reader would die on the first one)
        buf = b""
        while not self._stop:
            try:
                data = c.recv(4096)
            except TimeoutError:
                continue
            except OSError:
                return
            if not data:
                return
            buf += data
            *lines, buf = buf.split(b"\n")
            for line in lines:
                try:
                    cmd = json.loads(line).get("cmd")
                except (ValueError, AttributeError):
                    continue
                if isinstance(cmd, str) and cmd.strip():
                    self._cmds.put(cmd.strip().lstrip(":"))

    @property
    def connected(self) -> int:
        with self._lock:
            return len(self._clients)

    def publish(self, payload: dict) -> None:
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
        with self._lock:
            for c in list(self._clients):
                try:
                    c.settimeout(0.05)
                    c.sendall(data)
                except OSError:
                    self._clients.remove(c)

    def commands(self) -> list[str]:
        out = []
        while not self._cmds.empty():
            out.append(self._cmds.get())
        return out

    def close(self):
        self._stop = True
        self._srv.close()
        with self._lock:
            for c in self._clients:
                c.close()


class TelemetryClient:
    def __init__(self, port: int = PORT, host: str = "127.0.0.1"):
        self.sock = socket.create_connection((host, port), timeout=2)
        self.sock.settimeout(None)
        self._buf, self.latest, self.lock = b"", None, threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.sock.makefile("r"):
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                with self.lock:
                    self.latest = msg
        except OSError:
            pass
        with self.lock:
            self.latest = None  # the app went away

    def poll(self):
        with self.lock:
            return self.latest

    def send(self, cmd: str) -> None:
        self.sock.sendall((json.dumps({"cmd": cmd}) + "\n").encode())

    def close(self):
        self.sock.close()


def spawn_panel(port: int) -> str:
    """Open the sensing panel (kinetic-tui) attached to PORT: a tmux split inside tmux, else a terminal window. Returns a status line."""
    import os
    import shutil
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "kineticcomputing.interface.tui", "--port", str(port)]
    try:
        import textual  # noqa: F401
    except ImportError:
        return "sensing panel needs textual: uv run --group tui kinetic ... (or start kinetic-tui yourself)"
    if os.environ.get("TMUX") and shutil.which("tmux"):
        subprocess.Popen(["tmux", "split-window", "-h", "-d", " ".join(cmd)])
        return "sensing panel opened in a tmux split"
    for term, flag in (("kitty", []), ("gnome-terminal", ["--"]), ("xterm", ["-e"]), ("x-terminal-emulator", ["-e"])):
        if shutil.which(term):
            subprocess.Popen([term, *flag, *cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"sensing panel opened in {term}"
    return f"no terminal found: run  uv run --group tui kinetic-tui --port {port}"
