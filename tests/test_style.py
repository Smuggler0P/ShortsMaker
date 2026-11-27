"""Channel style, channel research, Gemini model fallback, who-wrote-what and the auto-post Yes / No."""
import json
import re

import pytest

import meta
import pipeline
import publish
import style
import writer
from test_writer import CLIP, GOOD, KEY, MODELS, VIDEO, R, gemini_reply


@pytest.fixture(autouse=True)
def tmp_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(writer, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(publish, "QUEUE_FILE", tmp_path / "queue.json")
    monkeypatch.setattr(style, "STYLE_DIR", tmp_path / "styles")
    monkeypatch.setattr(style, "RESEARCH_DIR", tmp_path / "research")
    monkeypatch.setattr(style, "research", lambda *a, **k: None)          # no network in tests
    monkeypatch.setattr(pipeline, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(meta, "_HIST_FILE", tmp_path / "history.json")
    monkeypatch.setattr(writer, "RETRY_PAUSE", 0)
    writer._state.update(last_error=None, last_ok=None, model=None)
    writer._cool.clear()


def connect(monkeypatch):
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: R(MODELS))
    writer.connect(KEY)


def answers(monkeypatch, per_model):
    """per_model: model name -> reply (or exception); others answer well. Returns the models called."""
    called = []

    def post(url, **kw):
        model = url.split("/models/")[1].split(":")[0]
        called.append(model)
        reply = per_model.get(model, gemini_reply(GOOD))
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(writer.requests, "post", post)
    return called


def err(code, status="", message=""):
    return R({"error": {"status": status, "message": message}}, code)


ALL = ["gemini-3-flash", "gemini-3-flash-preview", "gemini-3-flash-lite", "gemini-2.5-flash"]


def test_limit_or_missing_model_moves_to_next_and_rests(monkeypatch):
    connect(monkeypatch)
    called = answers(monkeypatch, {ALL[0]: err(429, "RESOURCE_EXHAUSTED", "limit PerDay"),
                                   ALL[1]: err(404, "NOT_FOUND", "gone"), ALL[2]: err(503, "UNAVAILABLE", "busy")})
    report = {}
    ai = writer.write(CLIP, VIDEO, None, False, [], report=report)
    assert ai["model"] == ALL[3] and called == [ALL[0], ALL[1], ALL[2], ALL[2], ALL[3]]   # server error: one retry
    assert report["failed"] is False and "usage limit reached" in report["reason"]
    resting = {r["model"] for r in writer.status()["resting"]}
    assert resting == {ALL[0], ALL[1], ALL[2]}
    called.clear()
    writer.write(CLIP, VIDEO, None, False, [])
    assert called == [ALL[3]]                                    # resting models are skipped...
    called.clear()
    writer.write(CLIP, VIDEO, None, False, [], force=True)
    assert called[0] == ALL[0]                                   # ...unless the user presses Retry


@pytest.mark.parametrize("reply, why", [(err(403, "PERMISSION_DENIED", "bad key"), "API key refused"),
                                        (writer.requests.ConnectionError("offline"), "no internet connection")])
def test_key_or_network_problem_stops_at_once(monkeypatch, reply, why):
    connect(monkeypatch)
    called = answers(monkeypatch, {m: reply for m in ALL})
    report = {}
    assert writer.write(CLIP, VIDEO, None, False, [], report=report) is None
    assert len(called) == 1 and report == {"failed": True, "reason": why}


def test_time_budget_stops_the_chain(monkeypatch):
    connect(monkeypatch)
    called = answers(monkeypatch, {})
    monkeypatch.setattr(writer, "BUDGET", 0)
    report = {}
    assert writer.write(CLIP, VIDEO, None, False, [], report=report) is None
    assert not called and "time limit" in report["reason"]


def test_style_is_saved_per_channel_and_reaches_gemini(monkeypatch):
    saved = style.save("IShowSpeed", {"types": ["quote", "nonsense"], "instructions": "talk like a friend",
                                      "examples": "BRO WHAT\n\nNO WAY", "always_tags": "#Speed, w", "never_tags": "gta6",
                                      "banned": ["froze"], "max_words": 99, "refs": ["@SomeChannel"]})
    assert saved["types"] == ["quote"] and saved["examples"] == ["BRO WHAT", "NO WAY"] and saved["max_words"] == 10
    assert saved["refs"] == ["https://www.youtube.com/@SomeChannel"]
    assert style.load("ishowspeed ")["instructions"] == "talk like a friend"      # same channel
    assert style.load("Other")["instructions"] == ""
    with pytest.raises(ValueError):
        style.save("X", {"refs": ["https://example.com/@a"]})
    connect(monkeypatch)
    sent = {}

    def post(url, json=None, **kw):
        sent["parts"] = json["contents"][0]["parts"]
        return gemini_reply(GOOD)
    monkeypatch.setattr(writer.requests, "post", post)
    found = style.summarize([{"title": "SPEED MET HIS TWIN 😳 #speedy", "views": 900, "kind": "shorts"}],
                            [{"tags": ["speed clips"], "description": "#wspeed"}])
    texts = pipeline.new_texts(VIDEO, CLIP, None, False, [], note="focus on Niko")
    monkeypatch.setattr(style, "research", lambda *a, **k: found)
    texts = pipeline.new_texts(VIDEO, CLIP, None, False, [], note="focus on Niko", frames=lambda: [b"jpg"])
    prompt = sent["parts"][0]["text"]
    for needle in ("talk like a friend", "BRO WHAT", "focus on Niko", "SPEED MET HIS TWIN", "speed clips", "wspeed",
                   "quote: words that were really said"):
        assert needle in prompt
    assert len(sent["parts"]) == 1                                  # frames are off unless the user allows them
    assert not any("FROZE" in h for h in texts["hook_options"])
    assert "speed" in texts["hashtags"] and "gta6" not in texts["hashtags"]
    assert "#gta6" not in texts["yt_description"] and "#speed" in texts["ig_caption"]
    style.save("IShowSpeed", {"frames": True})
    pipeline.new_texts(VIDEO, CLIP, None, False, [], frames=lambda: [b"jpg"])
    assert sent["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"


def test_every_text_says_who_wrote_it(monkeypatch):
    off = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    assert off["writer"] == "templates" and off["writer_failed"] is False          # no key: not a failure
    assert all(off["hook_sources"][h]["by"] for h in off["hook_options"])
    connect(monkeypatch)
    answers(monkeypatch, {})
    ai = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    assert ai["sources"]["yt_title"].startswith("gemini:")
    by = {ai["hook_sources"][h]["by"] for h in ai["hook_options"]}
    assert "gemini" in by and len(by) > 1                                          # mixed list, each labelled
    answers(monkeypatch, {m: err(429, "RESOURCE_EXHAUSTED", "quota") for m in ALL})
    style.save("IShowSpeed", {"instructions": "be short"})
    failed = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    assert failed["writer"] == "templates" and failed["writer_failed"] is True
    assert "usage limit reached (4 models)" in failed["writer_note"] and "not applied" in failed["writer_note"]


def make_meta(tmp_texts, **extra):
    d = pipeline.out_dir("OIeLbmyraRQ", "r01")
    d.mkdir(parents=True)
    (d / "short.mp4").write_bytes(b"x")
    m = {"video": {"id": "OIeLbmyraRQ", "title": VIDEO["title"], "channel": "IShowSpeed"}, "key": "r01",
         "start": CLIP["start"], "end": CLIP["end"], "hook": tmp_texts["hook"], "hook_options": tmp_texts["hook_options"],
         "texts": tmp_texts, "opts": {}, "posts": {}, "rendered": 1, **extra}
    pipeline._write_texts(d, m)


def test_failed_rewrite_keeps_gemini_texts_and_edits_are_marked(monkeypatch):
    connect(monkeypatch)
    answers(monkeypatch, {})
    make_meta(pipeline.new_texts(VIDEO, CLIP, None, False, []))
    m = pipeline.load_meta("OIeLbmyraRQ", "r01")
    same = m["texts"]["yt_description"].replace("\n", "\r\n")        # an untouched text, other line endings
    m = pipeline.update_texts("OIeLbmyraRQ", "r01", {"yt_title": "My own title", "yt_description": same})
    assert m["texts"]["sources"]["yt_title"] == "you" and m["texts"]["sources"]["yt_description"].startswith("gemini")
    answers(monkeypatch, {mm: err(429, "RESOURCE_EXHAUSTED", "quota") for mm in ALL})
    out = pipeline.rewrite_texts(VIDEO, CLIP, "OIeLbmyraRQ", "r01", False, True)
    assert "usage limit" in out["kept"] and out["texts"]["yt_title"] == "My own title"
    assert out["texts"]["writer"].startswith("gemini")


@pytest.mark.parametrize("say_yes", [True, False])
def test_held_auto_post_waits_for_the_answer(say_yes):
    make_meta(meta.build(CLIP, VIDEO, None))
    pipeline.hold_post("OIeLbmyraRQ", "r01", {"platforms": ["youtube", "instagram"], "at": 1.0, "every_hours": 0,
                                              "privacy": "private", "category": "gaming", "reason": "limit"})
    assert publish.queue() == []                                             # nothing posts by itself
    assert [h["key"] for h in pipeline.held_outputs()] == ["r01"]
    assert pipeline.answer_hold("OIeLbmyraRQ", "r01", say_yes) == []
    q = publish.queue()
    assert (sorted(i["platform"] for i in q) == ["instagram", "youtube"]) if say_yes else q == []
    assert all(i["at"] > 1000 and i["settings"]["privacy"] == "private" for i in q)   # past time -> now
    assert pipeline.held_outputs() == []
    with pytest.raises(FileNotFoundError):                                   # a second click does nothing
        pipeline.answer_hold("OIeLbmyraRQ", "r01", True)
    assert len(publish.queue()) == len(q)


def test_style_api(monkeypatch, tmp_path):
    import app as appmod
    from fastapi.testclient import TestClient
    monkeypatch.setattr(appmod, "_load_result", lambda v: {"video": {"id": v, "channel": "IShowSpeed"}, "clips": []})
    c = TestClient(appmod.app)
    r = c.post("/api/styles/OIeLbmyraRQ", json={"instructions": "short", "types": ["funny"]})
    assert r.status_code == 200
    assert c.get("/api/styles/OIeLbmyraRQ").json()["style"]["types"] == ["funny"]
    assert c.post("/api/styles/OIeLbmyraRQ", json={"refs": ["http://evil.test"]}).status_code == 400
    assert c.get("/api/held").json() == []
    assert c.post("/api/outputs/OIeLbmyraRQ/r01/held", json={"post": True}).status_code == 404
    assert json.loads(json.dumps(r.json()))["instructions"] == "short"


def test_fixed_hashtags_per_platform(monkeypatch):
    saved = style.save("IShowSpeed", {"yt_tags": "#youtube, speed", "ig_tags": "a1 a2 a3 a4 a5 a6", "never_tags": "a2"})
    assert saved["yt_tags"] == ["youtube", "speed"] and saved["ig_tags"] == ["a1", "a3", "a4", "a5"]
    templates = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    connect(monkeypatch)
    answers(monkeypatch, {})
    ai = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    assert ai["writer"].startswith("gemini")
    for texts in (templates, ai):
        yt = texts["yt_description"].split("\n")[-1].split()
        ig = texts["ig_caption"].split("\n")[-1].split()
        assert yt[:3] == ["#shorts", "#youtube", "#speed"] and len(yt) <= 5      # typed ones stay, even "youtube"
        assert ig == ["#reels", "#a1", "#a3", "#a4", "#a5"]
        assert [f"#{t}" for t in texts["hashtags"]] == yt                        # YouTube's tags
    style.save("IShowSpeed", {"ig_tags": "b1 b2 b3 b4 b5"})
    ig = pipeline.new_texts(VIDEO, CLIP, None, False, [])["ig_caption"].split("\n")[-1].split()
    assert ig == ["#b1", "#b2", "#b3", "#b4", "#b5"]                             # Instagram's limit of 5


def test_old_always_tags_fill_both_fields():
    path = style.STYLE_DIR / f"{style.key('Old')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"always_tags": ["carryislive", "viral", "youtube", "gta6"]}), encoding="utf-8")
    s = style.load("Old")
    assert s["yt_tags"] == s["ig_tags"] == ["carryislive", "gta6"] and "always_tags" not in s
    style.save("Old", {"yt_tags": [], "ig_tags": []})                            # emptied by hand: stays empty
    assert style.load("Old")["yt_tags"] == [] and style.load("Old")["ig_tags"] == []


def test_no_hashtag_appears_twice(monkeypatch):
    assert meta.strip_hashtags("Speed Is Done 😂 #shorts #speed") == "Speed Is Done 😂"
    assert meta.strip_hashtags("What #GTA6 Did To Speed #gta6") == "What GTA6 Did To Speed"
    assert meta.strip_hashtags("He Is #1 Now") == "He Is #1 Now"
    fixed = "#GTA6, gta6, IShowSpeed, shorts, reels"
    style.save("IShowSpeed", {"yt_tags": fixed, "ig_tags": fixed})
    templates = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    connect(monkeypatch)
    reply = gemini_reply({**GOOD, "yt_title": "Niko Walked In On Speed #gta6 #Shorts",
                          "yt_line": "Speed sees Niko #ishowspeed", "ig_line": "Who saw this coming? #GTA6 #reels",
                          "hashtags": ["#IShowSpeed", "GTA6", "gta6", "shorts", "nikobellic", "NikoBellic"]})
    answers(monkeypatch, {m: reply for m in ALL})
    ai = pipeline.new_texts(VIDEO, CLIP, None, False, [])
    assert ai["writer"].startswith("gemini")
    for texts in (templates, ai):
        for post in (texts["yt_title"] + " " + texts["yt_description"], texts["ig_caption"]):
            tags = re.findall(r"#\w+", post.lower())
            assert len(tags) == len(set(tags)) and "#gta6" in tags and "#ishowspeed" in tags, post
    assert "#nikobellic" in ai["yt_description"] and "#nikobellic" in ai["ig_caption"]      # the free place is used

