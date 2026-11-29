"""The temporary public link: one file, one address, and always closed again. No real tunnel is opened."""
import hashlib
import io
import threading

import pytest
import requests

import tunnel


def test_only_the_one_file_can_be_fetched(tmp_path):
    data = bytes(range(256)) * 1000
    (tmp_path / "short.mp4").write_bytes(data)
    (tmp_path / "secret.txt").write_text("no")
    server = tunnel._Server(("127.0.0.1", 0), tunnel._one_file(tmp_path / "short.mp4", "/key/short.mp4"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        r = requests.get(base + "/key/short.mp4", timeout=10)
        assert (r.status_code, r.content, r.headers["content-type"]) == (200, data, "video/mp4")
        r = requests.head(base + "/key/short.mp4", timeout=10)
        assert r.headers["content-length"] == str(len(data)) and not r.content
        for wanted, part in (("bytes=0-9", data[:10]), ("bytes=255990-", data[255990:]), ("bytes=-5", data[-5:]),
                             ("bytes=10-999999999", data[10:])):
            r = requests.get(base + "/key/short.mp4", headers={"Range": wanted}, timeout=10)
            assert (r.status_code, r.content) == (206, part)
        assert requests.get(base + "/key/short.mp4", headers={"Range": "bytes=999999999-"},
                            timeout=10).status_code == 416
        for other in ("/", "/key/", "/key/short.mp4x", "/secret.txt", "/short.mp4", "/robots.txt"):
            assert requests.get(base + other, timeout=10).status_code == 404
        assert requests.post(base + "/key/short.mp4", timeout=10).status_code == 501
    finally:
        server.shutdown()
        server.server_close()


class Program:
    def __init__(self, lines):
        self.stderr, self.stopped = iter(lines), False

    def poll(self):
        return None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0


def fake_cloudflared(tmp_path, monkeypatch, lines):
    started = []

    def popen(cmd, **kw):
        started.append((cmd, Program(lines)))
        return started[-1][1]
    monkeypatch.setattr(tunnel, "ensure_cloudflared", lambda log=None: tmp_path / "cloudflared.exe")
    monkeypatch.setattr(tunnel.subprocess, "Popen", popen)
    monkeypatch.setattr(tunnel, "WORK", tmp_path)
    (tmp_path / "short.mp4").write_bytes(b"video")
    return started


def test_link_works_inside_the_block_only(tmp_path, monkeypatch):
    started = fake_cloudflared(tmp_path, monkeypatch, [
        "INF |  https://some-quiet-words.trycloudflare.com  |", "INF Registered tunnel connection connIndex=0"])
    with tunnel.public_link(tmp_path / "short.mp4", settle=0) as url:
        cmd, program = started[0]
        local = cmd[cmd.index("--url") + 1] + url.split(".com", 1)[1]
        assert url.startswith("https://some-quiet-words.trycloudflare.com/") and url.endswith("/short.mp4")
        assert local.startswith("http://127.0.0.1:") and ":18410/" not in local    # never the app itself
        assert requests.get(local, timeout=10).content == b"video"
    assert program.stopped
    with pytest.raises(requests.ConnectionError):
        requests.get(local, timeout=10)


def test_link_that_cannot_open_says_so(tmp_path, monkeypatch):
    started = fake_cloudflared(tmp_path, monkeypatch, [
        '2026 ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": timeout'])
    with pytest.raises(RuntimeError, match="temporary link.*quick Tunnel"):
        with tunnel.public_link(tmp_path / "short.mp4", settle=0):
            pytest.fail("there is no link")
    assert started[0][1].stopped


def test_only_the_expected_program_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(tunnel, "CLOUDFLARED", tmp_path / "cloudflared.exe")
    monkeypatch.setattr(tunnel.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"something else"))
    with pytest.raises(RuntimeError, match="checksum"):
        tunnel.ensure_cloudflared()
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(tunnel, "SHA256", hashlib.sha256(b"something else").hexdigest())
    assert tunnel.ensure_cloudflared().read_bytes() == b"something else"
    monkeypatch.setattr(tunnel.urllib.request, "urlopen", None)          # already there: no second download
    assert tunnel.ensure_cloudflared().exists()
