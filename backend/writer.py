"""AI writer: Gemini writes the hooks, titles, captions and hashtags of a Short from what happened around
the moment. meta.build() (templates) is the backup: used when no key is set, Gemini fails, its free daily
limit is used up, or its answer doesn't pass our checks.

Setup: a free API key from Google AI Studio, pasted into ShortsMaker (Posting accounts -> AI writer).
It is stored in secrets/gemini.json only. The model is picked from the models your key can use (newest
"flash" that supports generateContent), so new Gemini versions need no code change.

What is sent to Google: the stream title, streamer name, the clip's transcript, top chat messages,
viewer comments and the hooks/titles already used on the channel. All of it is public stream data.
On the free tier Google may use prompts to improve its products.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time

import requests

import meta
from publish import SECRETS, _read, _write

API = "https://generativelanguage.googleapis.com/v1beta"
_state = {"last_error": None, "last_ok": None, "model": None}
_lock = threading.Lock()
SKIP_MODEL = re.compile(r"image|tts|audio|live|embed|vision|learnlm|gemma|aqa|exp-|thinking|robotics|computer|native",
                        re.IGNORECASE)

SCHEMA = {
    "type": "object",
    "properties": {
        "hooks": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 6},
        "yt_title": {"type": "string"},
        "yt_line": {"type": "string"},
        "ig_line": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
    "required": ["hooks", "yt_title", "yt_line", "ig_line", "hashtags"],
}


# ------------------------------------------------------------------------------------------ config
def _conf() -> dict:
    return _read("gemini.json") or {}


def status() -> dict:
    c = _conf()
    return {"connected": bool(c.get("api_key")), "model": c.get("model"), "models": c.get("models", [])[:6],
            "enabled": c.get("enabled", True), "last_error": _state["last_error"], "last_ok": _state["last_ok"]}


def _rank(name: str) -> tuple:
    """Newest flash first: gemini-3.5-flash > gemini-3-flash > gemini-2.5-flash; stable before preview;
    full flash before flash-lite (better writing), lite still kept as a fallback."""
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", name.split("gemini-")[-1])[:1]] or [0.0]
    return (nums[0], "lite" not in name, "preview" not in name, name)


AUTH_MODES = ("header", "query", "bearer")


def _auth(api_key: str, mode: str) -> tuple[dict, dict]:
    """(headers, params) for one way of sending the key. Old keys (AIza...) and the newer auth keys (AQ...,
    the AI Studio default since May 2026) are documented with the x-goog-api-key header; the other two
    are tried only if the header is refused."""
    if mode == "query":
        return {}, {"key": api_key}
    if mode == "bearer":
        return {"Authorization": f"Bearer {api_key}"}, {}
    return {"x-goog-api-key": api_key}, {}


def list_models(api_key: str, mode: str = "header") -> list[str]:
    headers, params = _auth(api_key, mode)
    r = requests.get(f"{API}/models", params={"pageSize": 200, **params}, headers=headers, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(_err(r))
    names = []
    for m in r.json().get("models", []):
        n = m.get("name", "").removeprefix("models/")
        if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in n and not SKIP_MODEL.search(n):
            names.append(n)
    return sorted(set(names), key=_rank, reverse=True)


def connect(api_key: str, model: str | None = None) -> dict:
    api_key = (api_key or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.\-]{20,200}", api_key):
        raise ValueError("That doesn't look like a Gemini API key (it starts with 'AQ.' or 'AIza').")
    models, mode, errors = None, None, []
    for m in AUTH_MODES:                      # find how this key must be sent
        try:
            models, mode = list_models(api_key, m), m
            break
        except RuntimeError as exc:
            errors.append(str(exc))
            if not re.match(r"(400|401|403)\b", str(exc)):
                break                         # not an auth problem (network, quota...): don't try other ways
    if models is None:
        raise RuntimeError(f"Google refused this key: {errors[0] if errors else 'unknown error'}")
    if not models:
        raise RuntimeError("This key can't use any Gemini Flash model.")
    if model and model not in models:
        raise ValueError(f"Model {model} isn't available for this key. Available: {', '.join(models[:5])}")
    chosen = model or models[0]
    _write("gemini.json", {"api_key": api_key, "model": chosen, "models": models, "enabled": True, "auth": mode})
    _state.update(last_error=None, model=chosen)
    return {"model": chosen, "models": models[:6]}


def set_options(enabled: bool | None = None, model: str | None = None) -> dict:
    c = _conf()
    if not c.get("api_key"):
        raise RuntimeError("Gemini is not connected")
    if enabled is not None:
        c["enabled"] = bool(enabled)
    if model:
        if model not in c.get("models", []):
            raise ValueError("unknown model")
        c["model"] = model
    _write("gemini.json", c)
    return status()


def disconnect() -> None:
    p = SECRETS / "gemini.json"
    if p.exists():
        p.unlink()
    _state.update(last_error=None, last_ok=None, model=None)


def _err(r) -> str:
    try:
        e = r.json().get("error", {})
        return f"{r.status_code} {e.get('status', '')}: {e.get('message', '')[:300]}"
    except Exception:
        return f"{r.status_code}: {r.text[:200]}"


# ------------------------------------------------------------------------------------------ prompt
def _prompt(ctx: dict) -> str:
    lang = ctx["language"]
    lang_rule = ("Write everything in English: the streamer and most viewers are outside India."
                 if lang == "en" else
                 "Write in Roman-script Hinglish (Hindi in English letters, the way Indian Instagram/YouTube "
                 "comments are written, e.g. 'BHAI YE KYA HO GAYA', 'CHAT PAGAL HO GAYA'). No Devanagari.")
    spicy_rule = ("SPICY mode: bolder, cheeky lines and spicy emojis (🥵🍑💦😏🫦👀) are wanted. Still no slurs, no strong "
                  "swearing, nothing sexual about real people." if ctx["spicy"] else
                  "Normal mode: punchy and fun, no swearing, no sexual innuendo. Normal emojis (🔥😂💀😭😳🤯👀).")
    used = "\n".join(f"- {u}" for u in ctx["used"][-40:]) or "- (none yet)"
    lines = "\n".join(f"[{s['s']:.0f}s] {s['text']}" for s in ctx["transcript"][:60]) or "(no speech)"
    chat = ", ".join(f"{c['text']} (x{c['count']})" for c in ctx["top_chat"][:12]) or "(no chat replay)"
    comments = "\n".join(f"- {c['text']} ({c['likes']} likes)" for c in ctx["comments"][:10]) or "- (none)"
    return f"""You write short-form video text for a stream-clipping channel (YouTube Shorts and Instagram Reels).

The clip:
- Streamer: {ctx['streamer']}
- Stream title: {ctx['stream_title']}
- Game / event: {ctx['game'] or 'unknown'}
- What the moment felt like (from chat): {ctx['emotion'] or 'unknown'}
- The key moment is at about {ctx['cause_s']}s into the clip; the clip is {ctx['duration_s']}s long.

What the streamer said in the clip (seconds from clip start):
{lines}

What chat spammed during the moment (with counts):
{chat}

Viewer comments that point at this moment (with likes):
{comments}

Hooks and titles this channel already used. Do NOT repeat them or their wording:
{used}

Write:
1. "hooks": 5 different hook lines for the text box at the top of the video. Max 6 words each, ALL CAPS,
   1-2 emojis at the end. Make viewers want to watch to the end. Use what actually happens (names, the
   streamer's words, what chat screamed). Different angles: curiosity, the reaction, a quote, the chat.
2. "yt_title": a clickbait YouTube Shorts title, max 70 characters, Title Case, 1 emoji, may include the
   streamer's name. Exciting but TRUE to the clip: never promise something that doesn't happen.
3. "yt_line": one or two sentences for the YouTube description about what happens (no links, no hashtags).
4. "ig_line": one catchy line for the Instagram caption, different from the title, 1-2 emojis.
5. "hashtags": 5-8 lowercase hashtags without '#': streamer, game/event, topic. No spaces, no generic spam.

{lang_rule}
{spicy_rule}
Never use slurs, hate, or claims about real people that the clip doesn't show. Return only the JSON."""


def context(clip: dict, video: dict, transcript: dict | None, spicy: bool, used: list[str]) -> dict:
    start = float(clip.get("start", 0))
    segs = (transcript or {}).get("segments") or []
    if not segs and clip.get("transcript"):           # StreamClipper's own transcript (stream seconds)
        segs = [{"s": float(t["start"]) - start, "e": float(t["end"]) - start, "text": t["text"]}
                for t in clip["transcript"]]
    cause = clip.get("cause")
    return {
        "streamer": meta._clean_name(video.get("channel")), "stream_title": video.get("title") or "",
        "game": meta.game_name(video.get("title")), "emotion": clip.get("dominant"),
        "cause_s": round(float(cause) - start) if cause is not None else "?",
        "duration_s": round(float(clip.get("end", start)) - start),
        "language": "hinglish" if (transcript or {}).get("mode") == "hinglish" else "en",
        "transcript": [{"s": float(s["s"]), "text": str(s["text"])[:200]} for s in segs],
        "top_chat": [{"text": str(c.get("text", ""))[:40], "count": int(c.get("count", 0))}
                     for c in clip.get("top_chat") or []],
        "comments": [{"text": re.sub(r"\s+", " ", str(c.get("text", "")))[:140], "likes": int(c.get("likes", 0) or 0)}
                     for c in clip.get("comments") or []],
        "spicy": bool(spicy), "used": [u for u in used if u],
    }


# ------------------------------------------------------------------------------------------ call
def _call(api_key: str, model: str, prompt: str, temperature: float, auth: str = "header") -> dict:
    base = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    gen = {"temperature": temperature, "maxOutputTokens": 4096, "responseMimeType": "application/json"}
    headers, params = _auth(api_key, auth)
    # newer API: responseJsonSchema; older: responseSchema; last resort: JSON mode + the prompt's format
    for extra in ({"responseJsonSchema": SCHEMA}, {"responseSchema": SCHEMA}, {}):
        r = requests.post(f"{API}/models/{model}:generateContent", headers=headers, params=params or None,
                          json={**base, "generationConfig": {**gen, **extra}}, timeout=45)
        if r.status_code == 400 and extra and "schema" in r.text.lower():
            continue                                   # this API version doesn't know that field: try the next
        if r.status_code != 200:
            raise RuntimeError(_err(r))
        data = r.json()
        cand = (data.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        if not text:
            raise RuntimeError(f"empty answer ({cand.get('finishReason') or data.get('promptFeedback')})")
        text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
        return json.loads(text)
    raise RuntimeError("model rejected every JSON setting")


def _clean_hook(h: str, emo: str | None, spicy: bool) -> str | None:
    h = re.sub(r"\s+", " ", str(h)).strip().strip('"')
    if not h or len(h) > 60 or not meta.clean_ok(h, spicy):
        return None
    words = meta._EMOJI_RE.sub(" ", h).split()
    if not 1 <= len(words) <= 8:
        return None
    letters = re.sub(r"[^A-Za-z]", "", h)
    h = h.upper() if letters else h
    if not meta.has_emoji(h):
        h = f"{h} {meta._emojis(random.Random(len(h)), emo, spicy)}"
    return h


def write(clip: dict, video: dict, transcript: dict | None, spicy: bool, used: list[str],
          fresh: bool = False) -> dict | None:
    """Gemini's texts, checked and cleaned, or None (caller falls back to templates)."""
    c = _conf()
    if not c.get("api_key") or not c.get("enabled", True):
        return None
    ctx = context(clip, video, transcript, spicy, used)
    prompt = _prompt(ctx)
    models = [c["model"]] + [m for m in c.get("models", []) if m != c["model"]][:2]
    last = None
    for model in models:
        try:
            out = _call(c["api_key"], model, prompt, 1.15 if fresh else 0.9, c.get("auth", "header"))
            emo = clip.get("dominant")
            hooks = []
            for h in out.get("hooks") or []:
                h2 = _clean_hook(h, emo, spicy)
                if h2 and all(meta.similarity(h2, x) < 0.6 for x in hooks) \
                        and all(meta.similarity(h2, u) < 0.7 for u in ctx["used"]):
                    hooks.append(h2)
            title = re.sub(r"\s+", " ", str(out.get("yt_title", ""))).strip().strip('"')
            if len(hooks) < 2 or not title or len(title) > 95 or not meta.clean_ok(title, spicy):
                raise RuntimeError("answer didn't pass the checks (hooks/title)")
            tags = []
            for t in out.get("hashtags") or []:
                t = re.sub(r"[^a-z0-9]", "", str(t).lower())
                if 2 < len(t) <= 30 and t not in tags and meta.clean_ok(t, spicy):
                    tags.append(t)
            with _lock:
                _state.update(last_error=None, last_ok=int(time.time()), model=model)
            return {"hooks": hooks[:5], "yt_title": title[:95], "yt_line": str(out.get("yt_line", ""))[:400].strip(),
                    "ig_line": str(out.get("ig_line", ""))[:200].strip(), "hashtags": tags[:8], "model": model}
        except Exception as exc:          # quota, network, bad JSON: try the next model, then templates
            last = f"{model}: {exc}"
    with _lock:
        _state["last_error"] = (last or "")[:400]
    return None


def merge(texts: dict, ai: dict, video: dict, clip: dict) -> dict:
    """Put Gemini's lines into the template texts. Credit line + link and #shorts/#reels stay ours."""
    name = video.get("channel") or ""
    tags = list(dict.fromkeys(["shorts"] + ai["hashtags"] + [t for t in texts.get("hashtags", []) if t != "shorts"]))[:9]
    pretty = " ".join(f"#{t}" for t in tags if t != "shorts")
    url = video.get("webpage_url") or f"https://www.youtube.com/watch?v={video.get('id')}"
    credit = f"Clipped from {name or 'the'} live stream: {url}&t={int(float(clip['start']))}s"
    title = ai["yt_title"]
    yt_title = title + " #shorts" if len(title) <= 88 and "#shorts" not in title.lower() else title
    options = ai["hooks"] + [h for h in texts.get("hook_options", []) if all(meta.similarity(h, a) < 0.6 for a in ai["hooks"])]
    return {**texts, "hook": ai["hooks"][0], "hook_source": "gemini", "hook_options": options[:7],
            "yt_title": yt_title,
            "yt_description": "\n".join([title, "", ai["yt_line"], "", credit, "", f"#shorts {pretty}"]).replace("\n\n\n", "\n\n"),
            "ig_caption": "\n".join([ai["ig_line"] or title, "", f"🎥 {name} (link in bio / full stream on YouTube)", "",
                                     f"#reels {pretty} #gaming #streamer"]),
            "hashtags": tags, "writer": f"gemini:{ai['model']}"}
