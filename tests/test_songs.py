"""Instagram songs: trending / search, the choice per Short and for all, and attaching it when posting."""
import json
from contextlib import contextmanager

import pytest
import requests

import app as appmod
import pipeline
import publish

TOKEN = "SECRET-PAGE-TOKEN"
SONG = {"id": "867574485949511", "title": "Legends", "artist": "stereogully", "kind": "music", "secs": 123.8,
        "link": "", "music_volume": 25, "video_volume": 90}


@pytest.fixture(autouse=True)
def tmp_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(publish, "QUEUE_FILE", tmp_path / "queue.json")
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(publish, "_reels", {})
    monkeypatch.setattr(publish, "_reels_paused_until", 0.0)
    publish._write("instagram.json", {"ig_user_id": "17", "page_token": TOKEN})


@pytest.fixture(autouse=True)
def link(monkeypatch):
    """No test opens a real tunnel. Returns what happened to the temporary link."""
    events = []

    @contextmanager
    def fake(file, log=None):
        events.append("open")
        try:
            yield "https://a-b.trycloudflare.com/key/short.mp4"
        finally:
            events.append("closed")
    monkeypatch.setattr(publish.tunnel, "public_link", fake)
    return events


class Resp:
    def __init__(self, data, code=200):
        self.data, self.status_code, self.text = data, code, json.dumps(data)

    def json(self):
        return self.data


def api():
    from fastapi.testclient import TestClient
    return TestClient(appmod.app, base_url="http://127.0.0.1:18410")


def fake_graph(monkeypatch, data, calls):
    def fake(method, url, **kw):
        calls.append((method, url, kw.get("params")))
        return Resp(data)
    monkeypatch.setattr(publish.requests, "request", fake)


def test_trending_and_search(monkeypatch):
    calls = []
    fake_graph(monkeypatch, {"audio": [
        {"audio_id": "1", "title": "A", "display_artist": "X", "audio_type": "music", "duration_in_ms": 12500,
         "download_url": "https://cdn.example/a.mp4", "cover_artwork_thumbnail_uri": "javascript:alert(1)"},
        {"audio_id": "2", "ig_username": "me", "audio_type": "original_sound",
         "on_platform_audio_preview_link": "https://www.instagram.com/reels/audio/2/"},
        {"audio_id": "../me", "title": "bad id"}], "paging": {"cursors": {"after": "NEXT"}}}, calls)
    r = api().get("/api/ig/audio").json()
    assert r["after"] == "NEXT" and [t["id"] for t in r["tracks"]] == ["1", "2"]
    a, b = r["tracks"]
    assert (a["secs"], a["preview"], a["cover"]) == (12.5, "https://cdn.example/a.mp4", "")
    assert (b["title"], b["artist"], b["link"]) == ("Untitled", "me", "https://www.instagram.com/reels/audio/2/")
    method, url, params = calls[-1]
    assert method == "GET" and url.endswith("/ig_audio") and params["audio_type"] == "music"
    assert "search_query" not in params and params["user_id"] == "17"        # no query = trending

    api().get("/api/ig/audio", params={"kind": "original_sound", "q": "  carry ", "after": "NEXT"})
    params = calls[-1][2]
    assert (params["audio_type"], params["search_query"], params["after"]) == ("original_sound", "carry", "NEXT")
    assert TOKEN not in json.dumps(r)


def test_one_song_and_bad_ids(monkeypatch):
    calls = []
    fake_graph(monkeypatch, {"audio_id": "55", "title": "T", "download_url": "https://cdn.example/t.mp4"}, calls)
    assert api().get("/api/ig/audio/55").json()["preview"] == "https://cdn.example/t.mp4"
    assert calls[-1][1].endswith("/55")
    n = len(calls)
    for bad in ("me", "17_insights", "5%3Ffields%3Dx", "%D9%A5"):    # never another address of the API
        assert api().get(f"/api/ig/audio/{bad}").status_code == 400
    assert len(calls) == n                                            # and nothing was sent to Instagram


def test_preview_file_comes_through_the_app(monkeypatch):
    calls, fetched = [], []
    fake_graph(monkeypatch, {"audio_id": "55", "download_url": "https://cdn.example/t.mp4?key=K"}, calls)

    def get(url, **kw):
        fetched.append(url)
        r = Resp({})
        r.content, r.raise_for_status = b"sound", lambda: None
        return r
    monkeypatch.setattr(publish.requests, "get", get)
    r = api().get("/api/ig/audio/55/preview")
    assert (r.status_code, r.content, r.headers["content-type"]) == (200, b"sound", "audio/mp4")
    assert fetched == ["https://cdn.example/t.mp4?key=K"]
    assert api().get("/api/ig/audio/me/preview").status_code == 400 and len(fetched) == 1

    def offline(url, **kw):
        raise requests.ConnectionError(f"failed: {url}")
    monkeypatch.setattr(publish.requests, "get", offline)
    r = api().get("/api/ig/audio/55/preview")
    assert r.status_code == 400 and "cdn.example" not in r.text and TOKEN not in r.text

    fake_graph(monkeypatch, {"audio_id": "55"}, calls)                  # a sound without a preview
    r = api().get("/api/ig/audio/55/preview")
    assert r.status_code == 400 and "no preview" in r.json()["detail"]


def test_song_kept_from_outside_apps_says_so(monkeypatch):
    def refused(method, url, **kw):
        return Resp({"error": {"message": "Unsupported get request. Object with ID '55' does not exist"}}, 400)
    monkeypatch.setattr(publish.requests, "request", refused)
    r = api().get("/api/ig/audio/55")
    assert r.status_code == 400 and "outside apps" in r.json()["detail"] and "Instagram app" in r.json()["detail"]


class Page:
    def __init__(self, html, code=200, url="https://www.instagram.com/reels/audio/1/"):
        self.html, self.status_code, self.url = html.encode(), code, url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, size):
        return (self.html[i:i + 7] for i in range(0, len(self.html), 7))      # the number arrives in pieces


def pages(monkeypatch, page, asked):
    def get(url, **kw):
        asked.append(url)
        assert "params" not in kw and TOKEN not in url + str(kw)             # no login of any kind
        return page
    monkeypatch.setattr(publish.requests, "get", get)


@pytest.mark.parametrize("text, count", [("104K", 104000), ("4M", 4_000_000), ("1.2M", 1_200_000), ("4,681", 4681)])
def test_reel_count_from_the_song_page(monkeypatch, text, count):
    asked = []
    pages(monkeypatch, Page(f'<head><meta property="og:description" content="{text} reels - Listen to X" /></head>'),
          asked)
    for _ in range(2):                                                       # the second time from memory
        assert api().get("/api/ig/audio/55/reels").json() == {"reels": text, "count": count}
    assert asked == ["https://www.instagram.com/reels/audio/55/"]


def test_reel_count_unknown_refused_and_bad_ids(monkeypatch):
    asked = []
    pages(monkeypatch, Page('<head><meta property="og:description" content="Listen to X" /></head>'), asked)
    assert api().get("/api/ig/audio/55/reels").json() == {"reels": "", "count": None}
    assert api().get("/api/ig/audio/me/reels").status_code == 400 and len(asked) == 1
    pages(monkeypatch, Page("", 429), asked)
    assert api().get("/api/ig/audio/56/reels").status_code == 400
    assert api().get("/api/ig/audio/57/reels").status_code == 400
    assert len(asked) == 2                           # turned away once: nothing more is asked for a while
    assert api().get("/api/ig/audio/55/reels").status_code == 200            # what is known stays


def test_errors_never_show_the_token(monkeypatch):
    def offline(method, url, **kw):
        raise requests.ConnectionError(f"failed: {url}?access_token={TOKEN}")
    monkeypatch.setattr(publish.requests, "request", offline)
    r = api().get("/api/ig/audio")
    assert r.status_code == 400 and TOKEN not in r.text
    publish.instagram_disconnect()
    assert "not connected" in api().get("/api/ig/audio").json()["detail"]


def test_song_choice_is_cleaned():
    assert publish.clean_audio(None) is None and publish.clean_audio({"id": "x1"}) is None
    s = publish.clean_audio({"id": "9", "music_volume": 500, "video_volume": 0, "link": "javascript:x",
                             "secs": "oops", "preview": "https://cdn.example/x"})
    assert (s["music_volume"], s["video_volume"], s["link"], s["secs"]) == (100, 1, "", 0)
    assert "preview" not in s                                        # temporary address: not stored
    assert publish.clean_audio({"id": "9"})["music_volume"] == publish.SONG_VOLUME
    assert publish.clean_audio({"id": "9", "music_volume": float("nan")})["music_volume"] in range(1, 101)
    assert appmod.Options(ig_audio=SONG).clean()["ig_audio"] == SONG
    assert appmod.Options().clean()["ig_audio"] is None


def _short(video_id, key, **extra):
    d = pipeline.out_dir(video_id, key)
    d.mkdir(parents=True)
    texts = {"yt_title": "t", "yt_description": "d", "ig_caption": "c"}
    m = {"key": key, "start": 1, "end": 20, "texts": texts, **extra}
    pipeline._write_texts(d, m)
    (d / "short.mp4").write_bytes(b"v")


def test_song_per_short_and_for_all():
    vid = "abcdefghijk"
    _short(vid, "one")
    _short(vid, "two", posts={"instagram": {"status": "queued"}})
    c = api()
    assert c.post(f"/api/outputs/{vid}/one/audio", json={"ig_audio": SONG}).status_code == 200
    assert pipeline.load_meta(vid, "one")["ig_audio"] == SONG
    assert "ig_audio" not in pipeline.load_meta(vid, "two")
    r = c.post(f"/api/outputs/{vid}/audio", json={"ig_audio": {**SONG, "title": "All"}}).json()
    assert sorted(r["keys"]) == ["one", "two"]
    two = pipeline.load_meta(vid, "two")
    assert two["ig_audio"]["title"] == "All" and two["posts"]["instagram"]["status"] == "queued"
    assert c.post(f"/api/outputs/{vid}/two/audio", json={"ig_audio": None}).status_code == 200
    assert pipeline.load_meta(vid, "two")["ig_audio"] is None
    assert pipeline.load_meta(vid, "one")["ig_audio"]["title"] == "All"          # only that Short changed
    assert c.post(f"/api/outputs/{vid}/one/audio", json={"ig_audio": {"id": "no"}}).status_code == 400
    assert c.post(f"/api/outputs/{vid}/one/audio", json={}).status_code == 422   # never removed by accident
    assert c.post(f"/api/outputs/{vid}/nope/audio", json={"ig_audio": SONG}).status_code == 404


def instagram(monkeypatch, link, states=("FINISHED",), audio_id=SONG["id"]):
    """A fake Instagram: `states` = what the containers report one after another (the last one repeats)."""
    sent, left = [], list(states)

    def fake(method, url, **kw):
        params = kw.get("params") or {}
        sent.append((method, url, params))
        if url.endswith("/media_publish"):
            link.append("publish")
            return Resp({"id": "M"})
        if url.endswith("/media"):
            return Resp({"id": "C"})
        if params.get("fields") == "status_code,status":
            return Resp({"status_code": left.pop(0) if len(left) > 1 else left[0]})
        return Resp({"permalink": "u", **({"audio_id": audio_id} if audio_id else {})})

    def upload(*a, **k):
        sent.append(("UPLOAD", "", {}))
        return Resp({"success": True})
    monkeypatch.setattr(publish.requests, "request", fake)
    monkeypatch.setattr(publish.requests, "post", upload)
    return sent


@pytest.mark.parametrize("song", [SONG, None])
def test_post_attaches_the_song_chosen_at_posting_time(tmp_path, monkeypatch, link, song):
    _short("abcdefghijk", "one")
    pipeline.set_audio("abcdefghijk", "one", song)
    sent = instagram(monkeypatch, link)
    publish._save_q([{"id": "1"}])
    kept = []
    publish._post_one({"id": "1", "video_id": "abcdefghijk", "key": "one", "platform": "instagram"},
                      pipeline.OUTPUT, lambda *a: kept.append(a[-1]))
    message = publish._load_q()[0]["message"]                       # what was sent is written down
    params = next(p for m, u, p in sent if u.endswith("/media"))
    uploads = [m for m, u, p in sent if m == "UPLOAD"]
    if song:       # Instagram downloads the video itself; the link is closed before publishing
        assert "song linked" in message and "volume 25" in message
        assert kept[0]["song"] == SONG and kept[0]["song_linked"] is True
        assert json.loads(params["audio_configuration"]) == \
            {"audio_id": SONG["id"], "audio_volume": 25, "video_volume": 90}
        assert params["video_url"].endswith("/short.mp4") and "upload_type" not in params and not uploads
        assert link == ["open", "closed", "publish"]
    else:          # as before: the file is uploaded, no link is opened
        assert "no song" in message and "song" not in kept[0]
        assert "audio_configuration" not in params and "video_url" not in params
        assert params["upload_type"] == "resumable" and uploads and link == ["publish"]


@pytest.mark.parametrize("audio_id, linked", [("9", True), (None, False)])
def test_says_whether_the_reel_really_got_the_song(tmp_path, monkeypatch, link, audio_id, linked):
    (tmp_path / "s.mp4").write_bytes(b"v")
    instagram(monkeypatch, link, audio_id=audio_id)
    r = publish.instagram_upload(tmp_path / "s.mp4", "c", audio=SONG, poll_every=0)
    assert r["song_linked"] is linked


def test_video_instagram_could_not_fetch_gets_a_new_link(tmp_path, monkeypatch, link):
    (tmp_path / "s.mp4").write_bytes(b"v")
    instagram(monkeypatch, link, states=("ERROR", "FINISHED"))
    publish.instagram_upload(tmp_path / "s.mp4", "c", audio=SONG, poll_every=0, retry_wait=0)
    assert link == ["open", "closed", "open", "closed", "publish"]
    link.clear()
    sent = instagram(monkeypatch, link, states=("ERROR",))
    with pytest.raises(RuntimeError, match="could not process.*Legends"):
        publish.instagram_upload(tmp_path / "s.mp4", "c", audio=SONG, poll_every=0, retry_wait=0)
    assert link == ["open", "closed"] * 3                     # never published
    assert not [m for m, u, p in sent if m == "UPLOAD"]       # and never sent without the song


def test_no_link_no_post(tmp_path, monkeypatch, link):
    (tmp_path / "s.mp4").write_bytes(b"v")
    sent = instagram(monkeypatch, link)

    def broken(file, log=None):
        raise RuntimeError("Could not open the temporary link (Cloudflare).")
    monkeypatch.setattr(publish.tunnel, "public_link", broken)
    with pytest.raises(RuntimeError, match="temporary link"):
        publish.instagram_upload(tmp_path / "s.mp4", "c", audio=SONG)
    assert sent == []


def test_original_sound_is_not_posted(tmp_path, monkeypatch, link):
    (tmp_path / "s.mp4").write_bytes(b"v")
    sent = instagram(monkeypatch, link)
    with pytest.raises(RuntimeError, match="original sound.*Nothing was posted"):
        publish.instagram_upload(tmp_path / "s.mp4", "c", audio={**SONG, "kind": "original_sound"})
    assert sent == [] and link == []


def test_refused_song_fails_the_post_and_says_why(tmp_path, monkeypatch, link):
    short = tmp_path / "s.mp4"
    short.write_bytes(b"v")
    published = []

    def fake(method, url, **kw):
        published.append(url)
        return Resp({"error": {"message": "Audio is not available"}}, 400)
    monkeypatch.setattr(publish.requests, "request", fake)
    with pytest.raises(RuntimeError, match='not available.*"Legends"'):
        publish.instagram_upload(short, "c", audio=SONG)
    assert len(published) == 1 and link == ["open", "closed"]     # nothing was tried without the song
