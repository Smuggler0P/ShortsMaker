"""Gemini writer against a fake API: model choice, JSON -> texts, schema fallback, quota -> templates."""
import json

import pytest

import meta
import publish
import writer

KEY = "AIza" + "x" * 35


@pytest.fixture(autouse=True)
def tmp_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "SECRETS", tmp_path / "secrets")
    monkeypatch.setattr(writer, "SECRETS", tmp_path / "secrets")
    writer._state.update(last_error=None, last_ok=None, model=None)


class R:
    def __init__(self, data, code=200):
        self._d, self.status_code, self.text = data, code, json.dumps(data)

    def json(self):
        return self._d


MODELS = {"models": [
    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3-flash-preview", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3-flash", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3-flash-lite", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3-flash-image", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-3-pro", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
]}
GOOD = {"hooks": ["NIKO SHOWED UP AND SPEED FROZE 😳", "CHAT SCREAMED NIKO 🔥", "WHAT THE FUCK WAS THAT 💀",
                  "SPEED WASN'T READY 😭", "THE GTA 6 SURPRISE 🤯"],
        "yt_title": "Speed Met Niko In GTA 6 And Lost It 😳", "yt_line": "Speed finally meets Niko in the final mission.",
        "ig_line": "Chat went feral for this one 🔥", "hashtags": ["ishowspeed", "#GTA6", "niko bellic", "gta6"]}
CLIP = {"start": 6061.3, "end": 6104.1, "cause": 6077.0, "dominant": "hype",
        "top_chat": [{"text": "NIKO", "count": 52}], "comments": [{"text": "1:41:16 Dihhh reveal ☠️", "likes": 28}]}
VIDEO = {"title": "🔴 BEATING GTA 6 RIGHT NOW 100% (FINAL MISSION)", "channel": "IShowSpeed", "id": "OIeLbmyraRQ"}


def gemini_reply(obj):
    return R({"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}, "finishReason": "STOP"}]})


def test_connect_picks_newest_stable_flash(monkeypatch):
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: R(MODELS))
    r = writer.connect(KEY)
    assert r["model"] == "gemini-3-flash"                       # newest, stable, full flash
    assert r["models"][:3] == ["gemini-3-flash", "gemini-3-flash-preview", "gemini-3-flash-lite"]
    assert "gemini-3-flash-image" not in r["models"] and "gemini-3-pro" not in r["models"]
    assert writer.status()["connected"] and writer.status()["model"] == "gemini-3-flash"
    with pytest.raises(ValueError):
        writer.connect("not a key")


def test_auth_key_format_and_fallback(monkeypatch):
    aq = "AQ.Ab8RN6LnAt_fake_key_for_tests_only_0123456789"     # the newer "auth key" format
    seen = []

    def get(url, params=None, headers=None, timeout=None):
        seen.append(("query" if "key" in (params or {}) else "header" if "x-goog-api-key" in (headers or {}) else "bearer"))
        if "key" in (params or {}):                              # pretend only ?key= works for this key
            return R(MODELS)
        return R({"error": {"status": "UNAUTHENTICATED", "message": "API keys are not supported here"}}, 401)
    monkeypatch.setattr(writer.requests, "get", get)
    assert writer.connect(aq)["model"] == "gemini-3-flash"
    assert seen == ["header", "query"] and writer._conf()["auth"] == "query"
    sent = {}
    monkeypatch.setattr(writer.requests, "post", lambda url, headers=None, params=None, json=None, timeout=None:
                        sent.update(headers=headers, params=params) or gemini_reply(GOOD))
    assert writer.write(CLIP, VIDEO, None, False, []) is not None
    assert sent["params"] == {"key": aq} and "x-goog-api-key" not in sent["headers"]
    # a network/quota error is not an auth problem: no other auth ways are tried
    seen.clear()
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: seen.append(1) or R({"error": {"message": "boom"}}, 500))
    with pytest.raises(RuntimeError):
        writer.connect(aq)
    assert len(seen) == 1


def test_write_merges_and_filters(monkeypatch):
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: R(MODELS))
    writer.connect(KEY)
    sent = {}

    def post(url, headers=None, json=None, timeout=None, **kw):
        sent["url"], sent["key"], sent["body"] = url, headers["x-goog-api-key"], json
        return gemini_reply(GOOD)
    monkeypatch.setattr(writer.requests, "post", post)
    ai = writer.write(CLIP, VIDEO, {"mode": "en", "segments": [{"s": 15, "e": 16, "text": "Feet off!"}]}, False, [])
    assert sent["url"].endswith("/models/gemini-3-flash:generateContent") and sent["key"] == KEY
    prompt = sent["body"]["contents"][0]["parts"][0]["text"]
    assert "NIKO (x52)" in prompt and "Dihhh reveal" in prompt and "Feet off!" in prompt and "English" in prompt
    assert all("FUCK" not in h for h in ai["hooks"]) and len(ai["hooks"]) == 4   # the swearing one was dropped
    assert ai["hashtags"] == ["ishowspeed", "gta6", "nikobellic"]
    texts = writer.merge(meta.build(CLIP, VIDEO, {"mode": "en", "segments": []}), ai, VIDEO, CLIP)
    assert texts["hook"] == "NIKO SHOWED UP AND SPEED FROZE 😳" and texts["writer"] == "gemini:gemini-3-flash"
    assert texts["yt_title"].endswith("#shorts") and "t=6061s" in texts["yt_description"]   # credit link is ours
    assert texts["ig_caption"].startswith("Chat went feral") and texts["hashtags"][0] == "shorts"
    assert len(texts["hook_options"]) > 4                                               # template options appended


def test_schema_field_fallback_and_quota(monkeypatch):
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: R(MODELS))
    writer.connect(KEY)
    seen = []

    def post(url, headers=None, json=None, timeout=None, **kw):
        gc = json["generationConfig"]
        seen.append((url.split("/models/")[1].split(":")[0], [k for k in gc if "chema" in k]))
        if "responseJsonSchema" in gc:
            return R({"error": {"status": "INVALID_ARGUMENT", "message": "Unknown name responseJsonSchema"}}, 400)
        return gemini_reply(GOOD)
    monkeypatch.setattr(writer.requests, "post", post)
    assert writer.write(CLIP, VIDEO, None, False, []) is not None
    assert seen[:2] == [("gemini-3-flash", ["responseJsonSchema"]), ("gemini-3-flash", ["responseSchema"])]

    # free daily limit used up on every model -> None (templates take over) and the error is shown
    monkeypatch.setattr(writer.requests, "post", lambda *a, **k: R(
        {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}, 429))
    assert writer.write(CLIP, VIDEO, None, False, []) is None
    assert "RESOURCE_EXHAUSTED" in writer.status()["last_error"]


def test_bad_answer_or_off_falls_back(monkeypatch):
    assert writer.write(CLIP, VIDEO, None, False, []) is None                # no key: templates, no call
    monkeypatch.setattr(writer.requests, "get", lambda *a, **k: R(MODELS))
    writer.connect(KEY)
    monkeypatch.setattr(writer.requests, "post", lambda *a, **k: gemini_reply({"hooks": ["FUCK THIS 💀"], "yt_title": "x",
                                                                               "yt_line": "", "ig_line": "", "hashtags": []}))
    assert writer.write(CLIP, VIDEO, None, False, []) is None                # fails our checks
    writer.set_options(enabled=False)
    calls = []
    monkeypatch.setattr(writer.requests, "post", lambda *a, **k: calls.append(1) or gemini_reply(GOOD))
    assert writer.write(CLIP, VIDEO, None, False, []) is None and not calls  # switched off: no call
