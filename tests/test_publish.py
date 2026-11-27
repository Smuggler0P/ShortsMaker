"""Posting (YouTube / Instagram) against fakes: request sequence, scheduling, queue rules."""
import json
import time

import pytest

import publish


@pytest.fixture(autouse=True)
def tmp_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(publish, "QUEUE_FILE", tmp_path / "queue.json")
    publish.set_limits(0, 0)          # limits have their own tests


class FakeResp:
    def __init__(self, data, code=200):
        self._d, self.status_code, self.text = data, code, json.dumps(data)

    def json(self):
        return self._d


def test_instagram_connect_picks_linked_page(monkeypatch):
    calls = []

    def fake(method, url, timeout=None, params=None, **kw):
        calls.append((method, url, params))
        if url.endswith("oauth/access_token"):
            assert params["grant_type"] == "fb_exchange_token"
            return FakeResp({"access_token": "LONG"})
        if url.endswith("me/accounts"):
            assert params["access_token"] == "LONG"
            return FakeResp({"data": [{"id": "p1", "name": "No IG", "access_token": "x"},
                                      {"id": "p2", "name": "My Page", "access_token": "PAGETOK",
                                       "instagram_business_account": {"id": "1789", "username": "me_clips"}}]})
        raise AssertionError(url)
    monkeypatch.setattr(publish.requests, "request", fake)
    r = publish.instagram_connect("app", "secret", "short")
    assert r == {"username": "me_clips", "page": "My Page", "other_accounts": 0}
    conf = json.loads((publish.SECRETS / "instagram.json").read_text())
    assert conf["ig_user_id"] == "1789" and conf["page_token"] == "PAGETOK"
    assert publish.instagram_status()["connected"]


def test_instagram_upload_sequence(tmp_path, monkeypatch):
    publish._write("instagram.json", {"ig_user_id": "1789", "page_token": "TOK", "username": "u"})
    short = tmp_path / "short.mp4"
    short.write_bytes(b"x" * 1234)
    seen = []
    status = iter(["IN_PROGRESS", "FINISHED"])

    def fake_req(method, url, timeout=None, params=None, **kw):
        seen.append((method, url.split("/v")[0], url.rsplit("/", 1)[-1], dict(params or {})))
        if method == "POST" and url.endswith("/1789/media"):
            assert params["media_type"] == "REELS" and params["upload_type"] == "resumable"
            assert params["caption"].startswith("Caption")
            return FakeResp({"id": "C1"})
        if method == "GET" and url.endswith("/C1"):
            return FakeResp({"status_code": next(status)})
        if url.endswith("media_publish"):
            assert params["creation_id"] == "C1"
            return FakeResp({"id": "M1"})
        if url.endswith("/M1"):
            return FakeResp({"permalink": "https://instagram.com/reel/abc"})
        raise AssertionError(url)

    def fake_post(url, data=None, timeout=None, headers=None):
        assert url.startswith("https://rupload.facebook.com/ig-api-upload/v") and url.endswith("/C1")
        assert headers["Authorization"] == "OAuth TOK" and headers["offset"] == "0" and headers["file_size"] == "1234"
        assert data.read() == b"x" * 1234
        seen.append(("UPLOAD",))
        return FakeResp({"success": True})
    monkeypatch.setattr(publish.requests, "request", fake_req)
    monkeypatch.setattr(publish.requests, "post", fake_post)
    r = publish.instagram_upload(short, "Caption #reels", 1200, poll_every=0)
    assert r == {"id": "M1", "url": "https://instagram.com/reel/abc"}
    order = [x[0] if x[0] == "UPLOAD" else x[2] for x in seen]
    assert order == ["media", "UPLOAD", "C1", "C1", "media_publish", "M1"]


def test_instagram_processing_error(tmp_path, monkeypatch):
    publish._write("instagram.json", {"ig_user_id": "1", "page_token": "T"})
    short = tmp_path / "s.mp4"; short.write_bytes(b"1")
    monkeypatch.setattr(publish.requests, "request", lambda m, u, **k: FakeResp(
        {"id": "C"} if u.endswith("/media") else {"status_code": "ERROR", "status": "bad codec"}))
    monkeypatch.setattr(publish.requests, "post", lambda *a, **k: FakeResp({}))
    with pytest.raises(RuntimeError, match="bad codec"):
        publish.instagram_upload(short, "c", poll_every=0)


def test_instagram_upload_retries_rupload_failure(tmp_path, monkeypatch):
    publish._write("instagram.json", {"ig_user_id": "1789", "page_token": "TOK"})
    short = tmp_path / "s.mp4"; short.write_bytes(b"x" * 10)
    made, sent = [], []

    def fake_req(method, url, timeout=None, params=None, **kw):
        if method == "POST" and url.endswith("/1789/media"):
            made.append(f"C{len(made)}")
            return FakeResp({"id": made[-1]})
        if method == "GET" and "/C" in url:
            return FakeResp({"status_code": "FINISHED"})
        if url.endswith("media_publish"):
            return FakeResp({"id": "M1"})
        return FakeResp({"permalink": "p"})

    def fake_post(url, data=None, timeout=None, headers=None):
        sent.append(url.rsplit("/", 1)[-1])
        if len(sent) < 3:
            return FakeResp({"debug_info": {"type": "ProcessingFailedError"}}, 400)
        return FakeResp({"success": True})
    monkeypatch.setattr(publish.requests, "request", fake_req)
    monkeypatch.setattr(publish.requests, "post", fake_post)
    r = publish.instagram_upload(short, "c", poll_every=0, retry_wait=0)
    assert r["id"] == "M1"
    assert sent == ["C0", "C0", "C1"]          # same container once more, then a fresh one


def test_instagram_upload_gives_up_with_clear_message(tmp_path, monkeypatch):
    publish._write("instagram.json", {"ig_user_id": "1789", "page_token": "TOK"})
    short = tmp_path / "s.mp4"; short.write_bytes(b"x")
    monkeypatch.setattr(publish.requests, "request", lambda m, u, **k: FakeResp({"id": "C"}))
    monkeypatch.setattr(publish.requests, "post", lambda *a, **k: FakeResp({"x": 1}, 400))
    with pytest.raises(RuntimeError, match="after 3 tries"):
        publish.instagram_upload(short, "c", poll_every=0, retry_wait=0)


def test_youtube_daily_limit_waits_and_retries(tmp_path, monkeypatch):
    out = tmp_path / "out"
    for k in ("r01", "r02"):
        d = out / "abcdefghijk" / k
        d.mkdir(parents=True)
        (d / "short.mp4").write_bytes(b"v")
        (d / "meta.json").write_text(json.dumps({"texts": {"yt_title": "T"}}))
    calls = []

    def limited(*a, **k):
        calls.append(k.get("publish_at"))
        raise RuntimeError('HttpError 400 "The user has exceeded the number of videos they may upload." uploadLimitExceeded')
    monkeypatch.setattr(publish, "youtube_upload", limited)
    a = publish.enqueue("abcdefghijk", "r01", "youtube", time.time() + 3 * 3600, {})   # scheduled for later
    b = publish.enqueue("abcdefghijk", "r02", "youtube", time.time() + 4 * 3600, {})
    publish.tick(out, lambda *x: None)
    q = {it["id"]: it for it in publish.queue()}
    assert q[a["id"]]["status"] == "queued" and "daily upload limit" in q[a["id"]]["message"]
    assert q[b["id"]]["status"] == "queued" and len(calls) == 1          # the 2nd one didn't even try
    assert publish.yt_hold_until() > time.time() + 5 * 3600
    assert publish.youtube_status()["paused_until"]
    publish.tick(out, lambda *x: None)
    assert len(calls) == 1                                                # still waiting
    # the wait is over and the planned time has passed: it uploads now, without an old publishAt
    publish._set_yt_hold(0)
    with publish._lock:
        qq = publish._load_q()
        for it in qq:
            it["at"] = time.time() - 60
        publish._save_q(qq)
    monkeypatch.setattr(publish, "youtube_upload", lambda *a, **k: calls.append(k.get("publish_at")) or {"id": "V", "url": "u"})
    publish.tick(out, lambda *x: None)
    assert calls[1:] == [None, None] and all(it["status"] == "done" for it in publish.queue())


class FakeYT:
    def __init__(self):
        self.body = None

    def videos(self):
        return self

    def insert(self, part, body, media_body, notifySubscribers):
        self.body = body

        class Req:
            def next_chunk(self, num_retries=0):
                return None, {"id": "VID123"}
        return Req()

    def thumbnails(self):
        class T:
            def set(self, videoId, media_body):
                class E:
                    def execute(self):
                        return {}
                return E()
        return T()


def test_youtube_upload_schedule_and_sanitize(tmp_path, monkeypatch):
    fake = FakeYT()
    monkeypatch.setattr(publish, "_yt_service", lambda: fake)
    short = tmp_path / "short.mp4"; short.write_bytes(b"v")
    cover = tmp_path / "cover.jpg"; cover.write_bytes(b"j")
    at = time.time() + 3 * 3600
    r = publish.youtube_upload(short, cover, "What <a> goal" + "!" * 120, "desc <b>", ["#shorts", "gta6"],
                               privacy="public", publish_at=at)
    st, sn = fake.body["status"], fake.body["snippet"]
    assert st["privacyStatus"] == "private" and st["publishAt"].endswith("Z")   # YouTube publishes it later
    assert st["selfDeclaredMadeForKids"] is False
    assert "<" not in sn["title"] and len(sn["title"]) <= 100 and sn["tags"] == ["shorts", "gta6"]
    assert sn["categoryId"] == "20"
    assert r["url"] == "https://youtube.com/shorts/VID123" and r["thumbnail"] == "set"
    publish.youtube_upload(short, None, "t", "d", [], privacy="unlisted")
    assert fake.body["status"]["privacyStatus"] == "unlisted" and "publishAt" not in fake.body["status"]


def test_queue_rules():
    a = publish.enqueue("abcdefghijk", "r01", "youtube", None, {})
    with pytest.raises(ValueError, match="Already queued"):
        publish.enqueue("abcdefghijk", "r01", "youtube", None, {})
    publish.enqueue("abcdefghijk", "r01", "youtube", None, {}, force=True)     # explicit "post again"
    publish.enqueue("abcdefghijk", "r01", "instagram", None, {})              # other platform is fine
    assert publish.cancel(a["id"]) and not publish.cancel(a["id"])
    slots = publish.next_slots(3, 2.0, platform="instagram")
    assert slots[1] - slots[0] == pytest.approx(7200) and slots[0] >= time.time() + 7200 - 5
    with pytest.raises(ValueError):
        publish.enqueue("abcdefghijk", "r01", "tiktok", None, {})


def test_worker_posts_due_item(tmp_path, monkeypatch):
    out = tmp_path / "out"
    d = out / "abcdefghijk" / "r01"
    d.mkdir(parents=True)
    (d / "short.mp4").write_bytes(b"v")
    (d / "meta.json").write_text(json.dumps({"texts": {"yt_title": "T", "yt_description": "D", "ig_caption": "C",
                                                       "hashtags": ["shorts"]}}))
    got = {}
    monkeypatch.setattr(publish, "instagram_upload", lambda short, cap, off, log: {"id": "M", "url": "u"} if cap == "C" else None)
    it = publish.enqueue("abcdefghijk", "r01", "instagram", time.time() - 1, {})
    publish._post_one(it, out, lambda v, k, p, info: got.update({p: info}))
    assert got["instagram"]["status"] == "done" and got["instagram"]["url"] == "u"
    assert publish.queue()[0]["status"] == "done"


def _noon(days=1):
    t = time.localtime(time.time() + days * 86400)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 8, 0, 0, 0, 0, -1))


def test_posting_limits_spread_new_posts():
    publish.set_limits(2, 4)
    t = _noon()
    ats = [publish.enqueue("abcdefghijk", f"r0{i}", "instagram", t, {})["at"] for i in range(3)]
    assert ats[0] == t and ats[1] == pytest.approx(t + 4 * 3600)       # the gap
    assert ats[2] == pytest.approx(t + 4 * 3600 + 86400, abs=3700) or ats[2] >= t + 86400 - 3700   # 2 a day
    assert time.localtime(ats[2])[:3] != time.localtime(t)[:3]
    assert publish.enqueue("abcdefghijk", "r09", "youtube", t, {})["at"] == t      # each platform on its own


def test_missed_posts_do_not_go_out_together(tmp_path, monkeypatch):
    out = tmp_path / "out"
    keys = ["r01", "r02", "r03"]
    for k in keys:
        d = out / "abcdefghijk" / k
        d.mkdir(parents=True)
        (d / "short.mp4").write_bytes(b"v")
        (d / "meta.json").write_text(json.dumps({"texts": {"ig_caption": "C"}}))
        publish.enqueue("abcdefghijk", k, "instagram", None, {})
    with publish._lock:                       # the app was closed: all three are overdue
        q = publish._load_q()
        for i, it in enumerate(q):
            it["at"] = time.time() - 3600 * (3 - i)
        publish._save_q(q)
    publish.set_limits(5, 3)
    sent, told = [], []
    monkeypatch.setattr(publish, "instagram_upload", lambda *a, **k: sent.append(1) or {"id": "M", "url": "u"})
    publish.tick(out, lambda v, k, p, info: told.append((k, info["status"])))
    publish.tick(out, lambda *x: None)
    q = {it["key"]: it for it in publish.queue()}
    assert len(sent) == 1 and q["r01"]["status"] == "done"
    assert q["r02"]["status"] == q["r03"]["status"] == "queued" and ("r02", "queued") in told
    assert q["r02"]["at"] >= time.time() + 3 * 3600 - 60 and q["r03"]["at"] >= q["r02"]["at"] + 3 * 3600 - 60

