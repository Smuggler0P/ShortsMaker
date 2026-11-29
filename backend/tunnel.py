"""A temporary public link to one finished Short, for Instagram to download.

Instagram attaches a song only to a video it fetches itself: a file uploaded straight to it is published without
the song. So while such a post is prepared, a tiny web server on this computer serves exactly that one file under
a random address, and cloudflared (Cloudflare's free "quick tunnel") gives that server a public https address.
Both are closed as soon as Instagram has the video. Nothing else on this computer is reachable through it.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import subprocess
import threading
import time
import urllib.request
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tools import EXE, VENV_SCRIPTS, WORK

# Cloudflare's own release; the checksum is the one published with it
VERSION = "2026.11.2"
DOWNLOAD = f"https://github.com/cloudflare/cloudflared/releases/download/{VERSION}/cloudflared-windows-amd64.exe"
SHA256 = "555b46c85582461d189cac30d14ad05480d612613801be9f110b8ce08c5b2113"
CLOUDFLARED = VENV_SCRIPTS / f"cloudflared{EXE}"
_ADDRESS = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com")     # not api.trycloudflare.com
_download_lock = threading.Lock()


def _checksum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_cloudflared(log=lambda m: None) -> Path:
    """The tunnel program, downloaded into .venv the first time. Only the expected file is ever kept."""
    with _download_lock:
        if CLOUDFLARED.exists() and _checksum(CLOUDFLARED) == SHA256:
            return CLOUDFLARED
        log("Downloading Cloudflare's tunnel program (about 55 MB, first time only)...")
        part = CLOUDFLARED.with_name(CLOUDFLARED.name + ".part")
        try:
            with urllib.request.urlopen(DOWNLOAD, timeout=120) as r, open(part, "wb") as out:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    out.write(chunk)
        except OSError as exc:
            raise RuntimeError(f"Could not download Cloudflare's tunnel program: {exc}") from exc
        if _checksum(part) != SHA256:
            part.unlink()
            raise RuntimeError("Cloudflare's tunnel program: checksum mismatch, not saved")
        part.replace(CLOUDFLARED)
        return CLOUDFLARED


def _one_file(file: Path, address: str):
    """A request handler that knows one address and one file; everything else is "not found"."""
    size = file.stat().st_size

    class OneFile(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self._send(body=False)

        def do_GET(self):
            self._send(body=True)

        def _send(self, body: bool):
            if self.path.split("?")[0] != address:
                return self.send_error(404)
            start, end = 0, size - 1
            wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if wanted and (wanted[1] or wanted[2]):
                if wanted[1]:
                    start = int(wanted[1])
                    end = min(int(wanted[2]), end) if wanted[2] else end
                else:                                       # "the last N bytes"
                    start = max(size - int(wanted[2]), 0)
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    return self.end_headers()
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if not body:
                return
            with open(file, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 18, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def log_message(self, *args):
            pass

    return OneFile


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass                    # a download that was broken off: Instagram simply asks again


@contextmanager
def public_link(file: Path, log=lambda m: None, wait: float = 60.0, settle: float = 8.0):
    """with public_link(short) as url: ... - the url works only inside the block."""
    program = ensure_cloudflared(log)
    address = f"/{secrets.token_urlsafe(24)}/short.mp4"
    server = _Server(("127.0.0.1", 0), _one_file(file, address))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = None
    try:
        # an empty config file: one the user may have for other tunnels must not apply here
        config = WORK / "cloudflared-empty.yml"
        config.write_text("", encoding="utf-8")
        log("Opening the temporary link...")
        process = subprocess.Popen(
            [str(program), "tunnel", "--config", str(config), "--no-autoupdate", "--url",
             f"http://127.0.0.1:{server.server_port}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        found, lines, ready = [], deque(maxlen=30), threading.Event()

        def read(stream):
            for line in stream:             # read for as long as it runs, or the program would stall
                lines.append(line.strip())
                match = _ADDRESS.search(line)
                if match and not found:
                    found.append(match[0])
                if found and "Registered tunnel connection" in line:
                    ready.set()
            ready.set()                     # the program ended

        threading.Thread(target=read, args=(process.stderr,), daemon=True).start()
        if not ready.wait(wait) or not found or process.poll() is not None:
            why = next((x for x in reversed(lines) if " ERR " in x), "")
            raise RuntimeError("Could not open the temporary link (Cloudflare). Check the internet connection and "
                               f"try again. {why[-200:]}".strip())
        time.sleep(settle)                  # a new address needs a few seconds before it works everywhere
        yield found[0] + address
    finally:
        if process:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
        server.shutdown()
        server.server_close()
