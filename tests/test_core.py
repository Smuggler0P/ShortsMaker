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


SPEED_CLIP = {"start": 6061.3, "end": 6104.1, "cause": 6077.0, "dominant": "hype",
              "top_chat": [{"text": "NIKO", "count": 52}, {"text": "wtf", "count": 44}, {"text": "NIKOOOOO", "count": 37},
                           {"text": "w", "count": 31}, {"text": "I WAS HERE", "count": 30}],
              "comments": [{"text": "1:41:16 \nDihhh reveal ☠️", "likes": 28}, {"text": "1:41:00 love you speed", "likes": 90},
                           {"text": "1:41:20 what the fuck was that", "likes": 50}],
              "speech_cues": [{"t": 6088.0, "text": "What's up, Paul?"}]}
SPEED_VIDEO = {"title": "🔴 BEATING GTA 6 RIGHT NOW 100% (FINAL MISSION)", "channel": "IShowSpeed", "id": "OIeLbmyraRQ"}


def test_hooks_come_from_the_moment():
    m = meta.build(SPEED_CLIP, SPEED_VIDEO, {"mode": "en", "segments": []})
    opts = " | ".join(m["hook_options"])
    assert "DIHHH REVEAL ☠️" in opts                       # liked viewer comment, timestamp stripped
    assert "LOVE YOU" not in opts                           # talking to the streamer: not a hook
    assert "FUCK" not in opts.upper() and "FUCK" not in m["yt_title"].upper()   # no swearing in normal mode
    assert "NIKO" in opts                                   # NIKO / NIKOOOOO merged into the chat subject
    assert "I WAS HERE" not in opts                         # pronoun chant is not a subject
    assert all(meta.has_emoji(h) for h in m["hook_options"]) and len(m["hook_options"]) >= 3
    assert m["context"] == {"chat_subject": "NIKO", "chat_word": "WTF", "game": "GTA 6"}
    assert m["yt_title"].endswith("#shorts") and "Gta 6" not in m["yt_title"]


def test_hooks_avoid_what_the_channel_already_used():
    first = meta.build(SPEED_CLIP, SPEED_VIDEO, {"mode": "en", "segments": []})
    again = meta.build(SPEED_CLIP, SPEED_VIDEO, {"mode": "en", "segments": []},
                       used=first["hook_options"] + [first["yt_title"]])
    strip = lambda s: meta._EMOJI_RE.sub("", s).strip()
    assert strip(again["hook"]) not in [strip(h) for h in first["hook_options"][:1]]
    assert again["yt_title"] != first["yt_title"]


def test_spicy_mode_and_swear_filter():
    s = meta.build(SPEED_CLIP, SPEED_VIDEO, {"mode": "en", "segments": []}, spicy=True)
    assert any(e in s["hook"] for e in meta.SPICY_EMOJI) or meta.has_emoji(s["hook"])
    assert s["spicy"] is True
    assert meta.clean_ok("THIS GOT NASTY", False) and not meta.clean_ok("WHAT THE FUCK", True)
    assert not meta.clean_ok("NICE ASS", False) and meta.clean_ok("NICE ASS", True)
    assert not meta.clean_ok("BHAI TUMARI LEKE CHOD DIYA", True)


def test_chat_subject_rules():
    assert meta.chat_subject([{"text": "50 HRS BRUH RESPECT+", "count": 40}, {"text": "VINI", "count": 20}])[0] == "VINI"
    assert meta.chat_subject([{"text": "SIT DOWN", "count": 40}, {"text": "lol", "count": 30}]) == (None, "LOL", 0)
    assert meta.game_name("GTA VI FIRST DAY") == "GTA 6" and meta.game_name("REAL MADRID VS CELTA") == "REAL MADRID"


def test_text_history_excludes_the_same_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(meta, "_HIST_FILE", tmp_path / "h.json")
    meta.remember("ch1", "vid/r01", "HOOK ONE 🔥", "Title One")
    meta.remember("ch1", "vid/r02", "HOOK TWO 🔥", "Title Two")
    assert set(meta.history("ch1")) == {"HOOK ONE 🔥", "Title One", "HOOK TWO 🔥", "Title Two"}
    assert "HOOK ONE 🔥" not in meta.history("ch1", exclude="vid/r01")     # re-rendering r01 doesn't avoid itself
    meta.remember("ch1", "vid/r01", "HOOK ONE B", "Title One B")           # replaced, not duplicated
    assert meta.history("ch1").count("HOOK ONE 🔥") == 0


def test_post_times_for_a_batch():
    import time as _t
    now = _t.time()
    start = now + 3600
    ap = {"start": start, "every_hours": 0.5, "times": {}}
    assert [round(pipeline.post_time(ap, k, n) - start) for n, k in enumerate(["a", "b", "c"])] == [0, 1800, 3600]
    assert pipeline.post_time({"times": {}, "every_hours": 3}, "a", 0) is None           # no start: after the queue
    custom = {"start": start, "every_hours": 1, "times": {"b": now + 7200}}
    assert round(pipeline.post_time(custom, "b", 5)) == round(now + 7200)                # its own time wins
    assert pipeline.post_time({"start": now - 99999, "every_hours": 1}, "a", 0) >= now - 1  # past start -> now


def test_auto_post_options_are_cleaned():
    import time as _t
    import app as appmod
    now = _t.time()
    o = appmod.Options(auto_post={"instagram": True, "every_hours": 0.5, "start": now + 600,
                                  "times": {"r01_0h10m00s": now + 900, "bad key!": now + 900, "r02": now - 99999,
                                            "r03": "soon"}}).clean()
    ap = o["auto_post"]
    assert ap["every_hours"] == 0.5 and round(ap["start"]) == round(now + 600)
    assert list(ap["times"]) == ["r01_0h10m00s"]                                          # bad / past / junk dropped
    assert appmod.Options(auto_post={"youtube": False, "instagram": False}).clean()["auto_post"] is None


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
