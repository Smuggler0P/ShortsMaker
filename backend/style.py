"""Per-channel writing style, and research on what the channel posted before.

Style (data/styles/<key>.json) is what the user typed in the "Hook & title style" box: hook types, free
instructions, example hooks, fixed hashtags for YouTube and for Instagram, hashtags never to use, banned phrases. It is stored per streamer
channel, so every stream of that channel uses it.

Research (data/research/<key>.json) is the public list of the channel's past Shorts and videos with their
view counts, plus the tags of the most viewed ones (yt-dlp, no API key). Extra reference channels can be
added in the style box. It is refreshed after 7 days. The AI writer reads both; the template writer can only
honour the hashtag and banned-phrase rules.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import meta
from tools import DATA

STYLE_DIR = DATA / "styles"
RESEARCH_DIR = DATA / "research"
MAX_AGE = 7 * 86400
RETRY_AFTER = 3600          # a failed study isn't repeated for every clip of a batch

HOOK_TYPES = {
    "curiosity": "makes the viewer wonder what happens next",
    "reaction": "about how the streamer reacts",
    "quote": "words that were really said in the clip",
    "chat": "what the live chat screamed or did",
    "funny": "plays up why it is funny",
    "shock": "plays up the surprise",
    "question": "asks the viewer a question",
    "roast": "playful teasing, never insulting",
}
DEFAULTS = {"types": [], "instructions": "", "examples": [], "yt_tags": [], "ig_tags": [], "never_tags": [], "banned": [],
            "max_words": 6, "learn": True, "refs": [], "frames": False}
_REF = re.compile(r"^https://(?:www\.|m\.)?youtube\.com/(channel/UC[\w-]{22}|@[\w.\-%]{2,100}|c/[\w.\-%]{1,100}|"
                  r"user/[\w.\-%]{1,100})(?:/(?:shorts|videos|streams|featured))?/?$")
_lock = threading.Lock()
_failed: dict[str, float] = {}


def key(channel: str | None) -> str:
    """File name for a channel. Made from the name, which every StreamClipper result has (the id may be missing)."""
    return "c_" + hashlib.sha1((channel or "_").strip().lower().encode("utf-8")).hexdigest()[:16]


def _read(path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------------------------------ style
def _lines(value, limit: int, length: int) -> list[str]:
    if isinstance(value, str):
        value = value.split("\n")
    out = [re.sub(r"\s+", " ", str(v)).strip()[:length] for v in value or []]
    return list(dict.fromkeys(v for v in out if v))[:limit]


def _tags(value) -> list[str]:
    if isinstance(value, str):
        value = re.split(r"[\s,]+", value)
    out = [re.sub(r"[^a-z0-9]", "", str(v).lower())[:30] for v in value or []]
    return list(dict.fromkeys(v for v in out if v))[:10]


def _fixed_tags(data: dict) -> tuple[list[str], list[str]]:
    """(YouTube, Instagram) fixed hashtags. A style saved before there were two fields has one "always_tags"
    list: it serves both, without the tags that fit every video."""
    if "yt_tags" not in data and "ig_tags" not in data:
        yt = ig = meta.pick_tags(_tags(data.get("always_tags")), 10)
    else:
        yt, ig = _tags(data.get("yt_tags")), _tags(data.get("ig_tags"))
    return list(yt), list(ig[:meta.IG_MAX])


def clean(data: dict) -> dict:
    refs = []
    for r in _lines(data.get("refs"), 3, 200):
        r = r.split("?")[0]
        if r.startswith("@"):
            r = f"https://www.youtube.com/{r}"
        elif r.startswith(("youtube.com", "www.youtube.com")):
            r = f"https://{r}"
        if not _REF.match(r):
            raise ValueError(f"Not a YouTube channel link: {r} (use https://www.youtube.com/@name)")
        refs.append(r)
    try:
        max_words = int(data.get("max_words", 6))
    except (TypeError, ValueError):
        max_words = 6
    never = _tags(data.get("never_tags"))
    yt, ig = _fixed_tags(data)
    return {"types": [t for t in HOOK_TYPES if t in (data.get("types") or [])],
            "instructions": str(data.get("instructions") or "").strip()[:800],
            "examples": _lines(data.get("examples"), 10, 120),
            "yt_tags": [t for t in yt if t not in never], "ig_tags": [t for t in ig if t not in never],
            "never_tags": never,
            "banned": _lines(data.get("banned"), 20, 40), "max_words": max(3, min(10, max_words)),
            "learn": bool(data.get("learn", True)), "refs": refs, "frames": bool(data.get("frames", False))}


def load(channel: str | None) -> dict:
    data = _read(STYLE_DIR / f"{key(channel)}.json") or {}
    yt, ig = _fixed_tags(data)
    data.pop("always_tags", None)
    return {**DEFAULTS, **data, "yt_tags": yt, "ig_tags": ig}


def save(channel: str | None, data: dict) -> dict:
    s = clean(data)
    _save(STYLE_DIR / f"{key(channel)}.json", {**s, "channel": channel, "saved": int(time.time())})
    return s


def wants_words(s: dict) -> bool:
    """True when the user asked for a writing style that only the AI writer can follow."""
    return bool(s.get("types") or s.get("instructions") or s.get("examples"))


def is_banned(text: str, s: dict) -> bool:
    low = (text or "").lower()
    return any(b.lower() in low for b in s.get("banned") or [])


def apply_rules(texts: dict, s: dict) -> dict:
    """The part of the style the template writer can follow: hashtag rules and banned phrases."""
    out = dict(texts)
    never, yt, ig = s.get("never_tags") or [], s.get("yt_tags") or [], s.get("ig_tags") or []
    if never or yt or ig:
        auto = (out.get("hashtags") or [])[1:]
        for k, first, fixed in (("yt_description", "shorts", yt), ("ig_caption", "reels", ig)):
            tags = meta.platform_tags(first, fixed, auto, never)
            if k == "yt_description":
                out["hashtags"] = tags                       # also sent to YouTube as the video's tags
            # the hashtag line is the last one: write it again from the final list
            body = (out.get(k) or "").rstrip().split("\n")
            if body and body[-1].startswith(f"#{first}"):
                body.pop()
            text = "\n".join(body)
            for t in never:
                text = re.sub(rf"[ \t]*#{t}(?![A-Za-z0-9_])", "", text, flags=re.IGNORECASE)
            out[k] = (text.rstrip() + "\n\n" + " ".join(f"#{t}" for t in tags)).rstrip()
    if s.get("banned"):
        options = [h for h in out.get("hook_options") or [] if not is_banned(h, s)]
        if options:
            out["hook_options"] = options
            if is_banned(out.get("hook", ""), s):
                out["hook"] = options[0]
    return out


# ------------------------------------------------------------------------------------------ research
def _extract(url: str, **opts) -> dict:
    import yt_dlp
    base = {"quiet": True, "no_warnings": True, "skip_download": True, "socket_timeout": 20}
    with yt_dlp.YoutubeDL({**base, **opts}) as ydl:
        # process=False for single videos: only the page's metadata (tags), no format work
        return ydl.extract_info(url, download=False, process=bool(opts.get("extract_flat"))) or {}


def _channel_url(video_url: str | None, channel_id: str | None) -> str | None:
    if not channel_id and video_url:
        channel_id = _extract(video_url, ignore_no_formats_error=True).get("channel_id")
    return f"https://www.youtube.com/channel/{channel_id}" if channel_id else None


def _list_tab(base: str, tab: str) -> list[dict]:
    try:
        info = _extract(f"{base}/{tab}", extract_flat="in_playlist", playlistend=60)
    except Exception:
        return []                       # a channel without a Shorts (or Videos) tab
    return [{"title": str(e["title"])[:150], "views": int(e["view_count"]), "kind": tab, "url": e.get("url"),
             "channel": info.get("channel")}
            for e in info.get("entries") or [] if e.get("title") and e.get("view_count")]


def _details(item: dict) -> dict:
    try:
        v = _extract(item["url"], ignore_no_formats_error=True)
        return {"tags": [str(t) for t in v.get("tags") or []], "description": str(v.get("description") or "")[:2000]}
    except Exception:
        return {"tags": [], "description": ""}


def _patterns(titles: list[str]) -> dict:
    """What the most viewed titles have in common (percent of titles)."""
    if not titles:
        return {}
    bare = [re.sub(r"#\S+", "", t).strip() for t in titles]

    def pct(test):
        return round(100 * sum(1 for t in bare if test(t)) / len(bare))

    def caps(t):
        letters = [c for c in t if c.isascii() and c.isalpha()]
        return bool(letters) and sum(c.isupper() for c in letters) > 0.8 * len(letters)
    return {"with_emoji": pct(lambda t: any(ord(c) > 0x2600 and not c.isalpha() for c in t)),
            "all_caps": pct(caps), "questions": pct(lambda t: "?" in t), "exclamations": pct(lambda t: "!" in t),
            "average_words": round(sum(len(t.split()) for t in bare) / len(bare), 1)}


def summarize(items: list[dict], details: list[dict]) -> dict:
    """items: past uploads with views; details: tags + description of the most viewed ones."""
    best = {}
    for kind, n in (("shorts", 20), ("videos", 10)):
        picked = sorted((i for i in items if i["kind"] == kind), key=lambda i: -i["views"])[:n]
        best[kind] = [{"title": i["title"], "views": i["views"], "channel": i.get("channel")} for i in picked]
    count: Counter = Counter()
    top = sorted(items, key=lambda i: -i["views"])[:max(20, len(items) // 3)]
    for i in top:
        count.update({t.lower() for t in re.findall(r"#(\w+)", i["title"])})
    for d in details:
        count.update({t.lower() for t in re.findall(r"#(\w+)", d.get("description", ""))})
    tag_count: Counter = Counter()
    for d in details:
        tag_count.update({t.lower().strip() for t in d.get("tags") or [] if t.strip()})
    return {"top_shorts": best["shorts"], "top_videos": best["videos"], "studied": len(items),
            "hashtags": [t for t, _ in count.most_common(20) if t != "shorts"],
            "tags": [t for t, _ in tag_count.most_common(20)],
            "patterns": _patterns([i["title"] for i in best["shorts"] + best["videos"]])}


def cached(channel: str | None) -> dict | None:
    return _read(RESEARCH_DIR / f"{key(channel)}.json")


def research(channel: str | None, video_url: str | None = None, channel_id: str | None = None,
             force: bool = False, log=lambda m: None) -> dict | None:
    """The channel's past titles and tags, from the cache or freshly studied. None when nothing could be read
    (the writer then works without it: research never blocks a Short)."""
    k = key(channel)
    refs = load(channel).get("refs") or []
    with _lock:
        old = cached(channel)
        if old and not force and old.get("refs") == refs and time.time() - old.get("fetched", 0) < MAX_AGE:
            return old
        if not force and time.time() - _failed.get(k, 0) < RETRY_AFTER:
            return old
        log("Studying the channel's past titles and tags...")
        try:
            bases = []
            try:
                own = _channel_url(video_url, channel_id)
                if own:
                    bases.append(own)
            except Exception:
                if not refs:
                    raise
            bases += [re.sub(r"/(shorts|videos|streams|featured)?/?$", "", r) for r in refs]
            items = []
            for base in dict.fromkeys(bases):
                for tab in ("shorts", "videos"):
                    items += _list_tab(base, tab)
            if not items:
                raise RuntimeError("no past uploads could be read")
            with ThreadPoolExecutor(4) as pool:
                top = sorted((i for i in items if i.get("url")), key=lambda i: -i["views"])[:8]
                details = list(pool.map(_details, top))
            out = {**summarize(items, details), "channel": channel, "refs": refs, "fetched": int(time.time())}
            _save(RESEARCH_DIR / f"{k}.json", out)
            _failed.pop(k, None)
            return out
        except Exception as exc:
            _failed[k] = time.time()
            log(f"Couldn't study the channel ({str(exc)[:120]}); writing without it")
            return old
