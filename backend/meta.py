"""Hook text, titles, descriptions and hashtags for a clip - templates for now (no API key).

Hook priority:
  1. something the streamer actually shouted near the moment ("WHAT A GOAL!", "BHAI YE KYA HUA")
  2. a template for the clip's emotion, in the caption language (English or Hinglish)
Everything is editable in the UI before rendering / posting. Later an LLM can replace templates.
"""
from __future__ import annotations

import random
import re
import string

HOOKS = {
    "en": {
        "hype": ["{S} WENT CRAZY", "CHAT EXPLODED FOR THIS", "THIS MOMENT WAS INSANE", "WAIT FOR IT..."],
        "funny": ["I CAN'T STOP LAUGHING", "CHAT WAS DYING", "{S} DID NOT EXPECT THIS", "HOW IS THIS REAL"],
        "shock": ["NOBODY SAW THIS COMING", "WAIT... WHAT?!", "{S} WAS SPEECHLESS", "THIS WAS UNREAL"],
        "sad": ["THIS ONE HURT", "CHAT WAS HEARTBROKEN", "PAIN.", "NOT LIKE THIS"],
        "love": ["THE MOST WHOLESOME MOMENT", "CHAT LOVED THIS", "THIS MADE MY DAY"],
        None: ["CHAT WENT CRAZY FOR THIS", "WAIT FOR IT...", "{S} WAS NOT READY"],
    },
    "hinglish": {
        "hype": ["{S} PAGAL HO GAYA", "CHAT PAGAL HO GAYA", "YE MOMENT INSANE THA", "BHAI KYA SCENE THA"],
        "funny": ["HASTE HASTE MAR GAYE", "BHAI YE KYA THA", "CHAT KI HASI NAHI RUKI", "{S} KO BHI NAHI PATA THA"],
        "shock": ["BHAI YE KYA HO GAYA", "KISI NE SOCHA NAHI THA", "{S} SHOCK HO GAYA", "YE SACH ME HUA?!"],
        "sad": ["YE DARD ALAG HAI", "CHAT RO PADA", "AISA NAHI HONA THA"],
        "love": ["SABSE WHOLESOME MOMENT", "CHAT KO YE BAHUT PASAND AAYA", "DIL KHUSH HO GAYA"],
        None: ["CHAT PAGAL HO GAYA", "END TAK DEKHNA", "{S} READY NAHI THA"],
    },
}
EMOTION_TAGS = {"hype": ["hype", "insane"], "funny": ["funny", "funnymoments"], "shock": ["shocking", "unexpected"],
                "sad": ["emotional"], "love": ["wholesome"], None: ["viral"]}
REACTION_WORDS = re.compile(
    r"\b(goal|what|no way|oh my god|omg|wtf|bro|bhai|let'?s go|yes|no+|wow|oh|kya|arre|chalo|holy|insane|sit down|"
    r"sheesh|clutch|ez|gg|run|jaldi)\b", re.IGNORECASE)
TITLE_STOP = {"live", "stream", "streaming", "reaction", "first", "day", "here", "welcome", "play", "plays", "playing",
              "the", "and", "with", "for", "you", "your", "this", "that", "from", "part", "episode", "ep", "full",
              "new", "today", "now", "is", "to", "of", "in", "on", "my", "vs", "ft", "feat", "stream1", "official"}


def _clean_name(channel: str | None) -> str:
    name = re.sub(r"\s+(live|gaming|official|tv)$", "", (channel or "").strip(), flags=re.IGNORECASE)
    return re.sub(r"^the\s+", "", name, flags=re.IGNORECASE) or "STREAMER"


def quote_hook(segments: list[dict], cause: float | None, max_words: int = 6) -> str | None:
    """A short, excited line the streamer said around the moment (times relative to the clip)."""
    best = None
    for s in segments or []:
        words = s["text"].split()
        if not (2 <= len(words) <= max_words):
            continue
        txt = s["text"].strip().strip(",")
        score = 0.0
        score += 2.0 if txt.endswith("!") else 0.0
        score += 1.5 * len(REACTION_WORDS.findall(txt))
        score += 1.0 if sum(c.isupper() for c in txt) > 0.6 * sum(c.isalpha() for c in txt) else 0.0
        if cause is not None:   # reactions come AFTER the moment: lines before it count less
            mid = (s["s"] + s["e"]) / 2
            score -= (cause - mid) / 4.0 if mid < cause else (mid - cause) / 15.0
        # skip loops like "vini vini vini vini"
        if len({w.lower().strip(",.!?") for w in words}) <= 1:
            score -= 2.0
        if score >= 2.0 and (best is None or score > best[0]):
            best = (score, txt)
    if not best:
        return None
    t = re.sub(r"\s+", " ", best[1]).upper()
    return t if t.endswith(("!", "?")) else t + "!"


def hashtags(stream_title: str, channel: str | None, emotion: str | None, limit: int = 3) -> list[str]:
    # split the title at separators ("|", "-", "vs") and keep up to 2 words per piece as one tag:
    # "REAL MADRID VS CELTA VIGO | LALIGA" -> realmadrid, celtavigo, laliga ; "GTA 6" / "GTA VI" -> gta6
    roman = {"II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6"}
    tags: list[str] = []
    for piece in re.split(r"\s*(?:[|:/\-–—!]+|\bvs\.?\b|\bx\b)\s*", stream_title or "", flags=re.IGNORECASE):
        words = re.findall(r"[A-Za-z0-9]+", piece)
        keep: list[str] = []
        for i, w in enumerate(words):
            if w.isdigit() or w.upper() in roman:
                if keep and keep[-1].lower() not in TITLE_STOP:
                    keep[-1] = keep[-1] + roman.get(w.upper(), w)
                continue
            if w.lower() in TITLE_STOP or len(w) < 3:
                if keep:
                    break
                continue
            keep.append(w)
            if len(keep) == 2:
                break
        if keep:
            tags.append("".join(keep).lower())
    seen, out = set(), []
    for t in tags:
        if t not in seen:
            seen.add(t); out.append(t)
    ch = re.sub(r"[^A-Za-z0-9]", "", _clean_name(channel)).lower()
    out = [t for t in out if not (ch and (t in ch or ch in t))][:limit]
    base = ([ch] if ch else []) + out + EMOTION_TAGS.get(emotion, EMOTION_TAGS[None])[:1]
    return list(dict.fromkeys(base))


def build(clip: dict, video: dict, transcript: dict | None, seed: int | None = None) -> dict:
    """Default texts for one clip. clip: StreamClipper clip; video: {title, channel, id, webpage_url}."""
    rnd = random.Random(seed if seed is not None else int(clip.get("start", 0)))
    lang = "hinglish" if (transcript or {}).get("mode") == "hinglish" else "en"
    emo = clip.get("dominant")
    S = _clean_name(video.get("channel")).upper()
    cause = None
    if clip.get("cause") is not None:
        cause = float(clip["cause"]) - float(clip["start"])
    quote = quote_hook((transcript or {}).get("segments") or [], cause)
    template = rnd.choice(HOOKS[lang].get(emo) or HOOKS[lang][None]).format(S=S)
    hook = quote or template
    tags = hashtags(video.get("title") or "", video.get("channel"), emo)
    pretty = " ".join(f"#{t}" for t in tags)
    # capwords, not .title(): "LET'S GO" -> "Let's Go" (not "Let'S Go")
    title_core = (string.capwords(quote.lower()).rstrip("!") + "!" if quote else string.capwords(template.lower()))
    yt_title = f"{title_core} | {_clean_name(video.get('channel'))}"
    if len(yt_title) > 90:
        yt_title = yt_title[:87] + "..."
    url = video.get("webpage_url") or f"https://www.youtube.com/watch?v={video.get('id')}"
    credit = f"Clipped from {video.get('channel') or 'the'} live stream: {url}&t={int(clip['start'])}s"
    yt_desc = "\n".join([title_core, "", credit, "", f"#shorts {pretty}"])
    ig_caption = "\n".join([f"{title_core} 🔥" if emo == "hype" else title_core, "",
                            f"🎥 {video.get('channel') or ''} (link in bio / full stream on YouTube)", "",
                            f"#reels {pretty} #gaming #streamer"])
    return {"hook": hook, "hook_source": "streamer quote" if quote else "template", "hook_options":
            list(dict.fromkeys(([quote] if quote else []) + [h.format(S=S) for h in HOOKS[lang].get(emo) or HOOKS[lang][None]])),
            "yt_title": yt_title + " #shorts" if len(yt_title) < 90 else yt_title,
            "yt_description": yt_desc, "ig_caption": ig_caption, "hashtags": ["shorts"] + tags, "language": lang}
