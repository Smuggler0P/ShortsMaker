"""Offline tests: fetch index parsing, layout geometry, captions, texts, API safety."""
import struct

import cv2
import numpy as np
import pytest

import captions
import fetch
import layout
import meta
import pipeline
import render


# ---------------------------------------------------------------- fetch: sidx
def _box(typ, payload):
    return struct.pack(">I4s", 8 + len(payload), typ.encode()) + payload


def _fake_mp4(seg_sizes, seg_dur=5.0, timescale=1000, ept=2000):
    ftyp = _box("ftyp", b"isom" + b"\0" * 8)
    moov = _box("moov", b"\0" * 40)
    refs = b"".join(struct.pack(">III", n, int(seg_dur * timescale), 0x90000000) for n in seg_sizes)
    sidx_payload = bytes([0, 0, 0, 0]) + struct.pack(">II", 1, timescale) + struct.pack(">II", ept, 0) \
        + struct.pack(">HH", 0, len(seg_sizes)) + refs
    head = ftyp + moov + _box("sidx", sidx_payload)
    body = b"".join(bytes([i % 256]) * n for i, n in enumerate(seg_sizes))
    return head, head + body


def test_emoji_hook_is_drawn_as_image(tmp_path):
    assert captions.has_emoji("UNEXPECTED SHOWER🥵💦") and not captions.has_emoji("WHAT A GOAL!")
    assert captions._runs("SHOWER🥵💦!") == [(False, "SHOWER"), (True, "🥵💦"), (False, "!")]
    w, h = captions.render_hook_png("UNEXPECTED SHOWER🥵💦", tmp_path / "h.png")
    img = cv2.imread(str(tmp_path / "h.png"), cv2.IMREAD_UNCHANGED)
    assert img.shape[:2] == (h, w) and img.shape[2] == 4 and w <= 920
    # the box is filled and the corners outside the box stay transparent where line widths differ
    assert img[h // 2, w // 2, 3] == 255
    # an empty hook must not be drawn by libass when the image is used
    ass = captions.build_ass([], 5, {"hook": "", "hook_y": 300})
    assert "Dialogue: 2" not in ass


def test_sidx_index_and_range(tmp_path, monkeypatch):
    sizes = [1000, 2000, 1500, 3000, 2500]
    head, data = _fake_mp4(sizes)
    monkeypatch.setattr(fetch, "_get", lambda url, h, a, b, retries=4: data[a:b + 1])
    f = {"url": "x", "headers": {}}
    idx = fetch.read_index(f)
    assert len(idx["segments"]) == 5
    assert idx["segments"][0]["t"] == pytest.approx(2.0)
    assert idx["segments"][0]["a"] == len(head)
    assert idx["init"].startswith(data[:8]) and b"moov" in idx["init"]
    # clip 8..14 s -> segments starting 7 s and 12 s (t = 2, 7, 12, 17, 22)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        t0 = fetch._fetch_range(f, idx, 8.0, 14.0, tmp_path / "v.mp4", pool)
    assert t0 == pytest.approx(7.0)
    out = (tmp_path / "v.mp4").read_bytes()
    assert out == idx["init"] + bytes([1]) * 2000 + bytes([2]) * 1500


# ---------------------------------------------------------------- layout
def test_letterbox_and_cam_box():
    frames = np.zeros((6, 540, 960, 3), np.uint8)
    rng = np.random.default_rng(0)
    for i in range(6):
        noise = rng.integers(40, 255, (480, 960, 3), dtype=np.uint8)
        frames[i, 30:510] = cv2.GaussianBlur(noise, (0, 0), 6)                    # moving "game"
        frames[i, 60:260, 700:940] = 90                                            # still webcam box
        frames[i, 120:180, 790:850] = 200                                          # face inside it
    top, bot = layout.letterbox(frames)
    assert top == pytest.approx(30 / 540, abs=0.01) and bot == pytest.approx(510 / 540, abs=0.01)
    box, how = layout.cam_box(frames, {"cx": 820, "cy": 150, "w": 60, "h": 60}, (top, bot))
    assert abs(box[0] - 700) < 12 and abs(box[1] - 60) < 12 and abs(box[2] - 940) < 12 and abs(box[3] - 260) < 12


@pytest.mark.parametrize("lay", render.LAYOUTS)
def test_plan_crops_inside_frame(lay):
    det = {"kind": "split", "cam": [0.78, 0.15, 1.0, 0.41], "game": [0, 0.03, 1, 0.95],
           "face": [0.88, 0.27, 0.05], "face_path": [[0.0, 0.4], [5.0, 0.6]]}
    p = render.plan(lay, det, 1920, 1080, {})
    assert p["layout"] == lay
    import re
    for w, h, x, y in re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", p["graph"]):
        w, h, x, y = map(int, (w, h, x, y))
        assert 0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080 and w % 2 == 0 and h % 2 == 0
    assert 0 < p["caption_y"] < 1920 and 0 < p["hook_y"] < 1920


def test_split_game_crop_avoids_webcam():
    det = {"cam": [0.6, 0.0, 0.7, 0.3], "game": [0, 0, 1, 1], "face": [0.65, 0.15, 0.03]}
    p = render.plan("game_top", det, 1920, 1080, {})
    import re
    w, h, x, y = map(int, re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", p["graph"])[0])
    assert x + w <= 0.6 * 1920 + 2 or x >= 0.7 * 1920 - 2


def test_layout_fallbacks():
    assert render.plan("game_top", {"game": [0, 0, 1, 1]}, 1920, 1080, {})["layout"] == "blur_fit"
    assert render.plan("face", {"game": [0, 0, 1, 1]}, 1920, 1080, {})["layout"] == "center"


# ---------------------------------------------------------------- captions
def test_clean_words_collapses_loops():
    ws = [{"w": "vini,", "s": i * 0.3, "e": i * 0.3 + 0.25} for i in range(40)] + [{"w": "goal!", "s": 13, "e": 13.4}]
    out = captions.clean_words(ws)
    assert [w["w"] for w in out] == ["vini,", "vini,", "vini,", "goal!"]


def test_chunks_and_ass():
    ws = [{"w": w, "s": i * 0.4, "e": i * 0.4 + 0.35} for i, w in enumerate("what a goal bro no way".split())]
    ch = captions.chunk_words(ws, 3)
    assert [len(c) for c in ch] == [3, 3]
    ass = captions.build_ass(ws, 5.0, {"caption_y": 1200, "hook_y": 300, "hook": "WHAT {A} GOAL", "emotion": "funny"})
    assert ass.count("Dialogue: 1,") == 6 and "\\pos(540,1200)" in ass
    assert "WHAT (A) GOAL" in ass                       # braces can't inject override tags
    assert captions.ass_color("4CFF5A") in ass          # funny = green highlight


def test_words_from_segments():
    w = captions.words_from_segments([{"s": 1, "e": 2, "text": "what a goal"}, {"s": 3, "e": 4, "text": ""}])
    assert [x["w"] for x in w] == ["what", "a", "goal"] and w[0]["s"] == 1 and w[-1]["e"] == pytest.approx(2)


# ---------------------------------------------------------------- texts
def test_hashtags_and_names():
    assert meta.hashtags("REAL MADRID VS CELTA VIGO | LALIGA LIVE REACTION!!", "YjR", "hype")[:4] == \
        ["yjr", "realmadrid", "celtavigo", "laliga"]
    assert "gta6" in meta.hashtags("GTA VI FIRST DAY! WELCOME TO VICE CITY", "The RawKnee Live", None)
    assert meta._clean_name("The RawKnee Live") == "RawKnee"


def test_quote_hook_prefers_reaction_after_moment():
    segs = [{"s": 0, "e": 1, "text": "grater noida laga hai"}, {"s": 30, "e": 33, "text": "SIT DOWN SELTA VIGO!"},
            {"s": 36, "e": 37, "text": "What a goal!"}, {"s": 10, "e": 14, "text": "vini vini vini"}]
    assert meta.quote_hook(segs, 16) in ("WHAT A GOAL!", "SIT DOWN SELTA VIGO!")
    m = meta.build({"start": 100, "end": 140, "cause": 116, "dominant": "hype"},
                   {"title": "GTA 6", "channel": "Markaroni", "id": "abcdefghijk"}, {"mode": "hinglish", "segments": []})
    assert m["language"] == "hinglish" and m["hook"] and "t=100s" in m["yt_description"]


# ---------------------------------------------------------------- pipeline / API safety
def test_ids_are_safe():
    assert pipeline.clip_key({"rank": 2, "start": 3725}) == "r02_1h02m05s"
    with pytest.raises(ValueError):
        pipeline.out_dir("../etc", "x")
    with pytest.raises(ValueError):
        pipeline.out_dir("abcdefghijk", "../x")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import app as appmod
    monkeypatch.setattr(appmod, "STREAMCLIPPER_DATA", tmp_path / "sc")
    monkeypatch.setattr(appmod, "IMPORTS", tmp_path / "imports")
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path / "out")
    return TestClient(appmod.app, base_url="http://127.0.0.1:18410")


def test_api_security(client):
    assert client.get("/api/sources", headers={"Host": "evil.com"}).status_code == 403
    assert client.post("/api/make", content="x=1", headers={"Content-Type": "text/plain"}).status_code == 415


def test_import_and_list(client):
    bad = client.post("/api/import", json={"result": {"video": {"id": "../../x"}, "clips": []}})
    assert bad.status_code == 400
    res = {"video": {"id": "abcdefghijk", "title": "T", "channel": "C"},
           "clips": [{"rank": 1, "start": 10, "end": 40, "dominant": "funny"}]}
    assert client.post("/api/import", json={"result": res}).status_code == 200
    src = client.get("/api/sources").json()
    assert src[0]["id"] == "abcdefghijk" and src[0]["clips"] == 1
    one = client.get("/api/sources/abcdefghijk").json()
    assert one["clips"][0]["key"] == "r01_0h00m10s"
    assert client.post("/api/make", json={"video_id": "abcdefghijk", "keys": []}).status_code == 400
