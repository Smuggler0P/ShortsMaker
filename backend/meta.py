"""Hook text, titles, descriptions and hashtags for a clip, built from what actually happened around the
moment (no AI model, no API key).

Sources of a hook, best first:
  1. a timestamped viewer comment with likes ("1:41:16 Dihhh reveal ☠️")
  2. something the streamer shouted near the moment ("WHAT A GOAL!")
  3. what chat spammed: a name or thing ("NIKO" -> "CHAT SCREAMED NIKO") or a reaction word ("WTF")
  4. a large template pool per emotion, in English or Hinglish, with the streamer / game / chat subject
Every candidate gets emojis (normal or spicy) and is scored; candidates that look like hooks / titles
already used on this channel are pushed down, so Shorts of the same streamer don't repeat themselves.
Everything stays editable in the UI. When a Gemini key is set, writer.py writes the texts and these
templates are the backup (no key, quota used up, network error, or an answer that fails the checks).
"""
from __future__ import annotations

import json
import math
import random
import re
import string
import threading

from tools import DATA

# ------------------------------------------------------------------------------------------ templates
HOOKS = {
    "en": {
        "hype": ["{S} WENT CRAZY", "CHAT EXPLODED FOR THIS", "THIS MOMENT WAS INSANE", "WAIT FOR IT...",
                 "{S} LOST HIS MIND", "THE WHOLE CHAT STOOD UP", "NOBODY WAS READY FOR THIS", "THIS IS WHY WE WATCH",
                 "{S} CAN'T BELIEVE IT", "PEAK {S} MOMENT", "THE LOUDEST MOMENT OF THE STREAM", "{GAME} GOT INSANE",
                 "CHAT COULDN'T HANDLE THIS", "{S} WAS SCREAMING"],
        "funny": ["I CAN'T STOP LAUGHING", "CHAT WAS DYING", "{S} DID NOT EXPECT THIS", "HOW IS THIS REAL",
                  "{S} WAS NOT READY", "THIS IS TOO FUNNY", "I'M CRYING", "WHY DID THIS HAPPEN",
                  "{S} REALLY SAID THAT", "WORST TIMING EVER", "THE FUNNIEST MOMENT OF THE STREAM",
                  "{GAME} IS HILARIOUS", "CHAT WILL NEVER LET THIS GO"],
        "shock": ["NOBODY SAW THIS COMING", "WAIT... WHAT?!", "{S} WAS SPEECHLESS", "THIS WAS UNREAL",
                  "{S} SAW SOMETHING HE SHOULDN'T", "WHAT DID I JUST WATCH", "{S} FROZE", "THIS CAN'T BE REAL",
                  "CHAT WENT SILENT... THEN THIS", "{GAME} DID WHAT?!", "THE TWIST NOBODY EXPECTED",
                  "{S}'S FACE SAYS IT ALL"],
        "sad": ["THIS ONE HURT", "CHAT WAS HEARTBROKEN", "PAIN.", "NOT LIKE THIS", "{S} DIDN'T DESERVE THIS",
                "THE SADDEST MOMENT OF THE STREAM", "WE DON'T TALK ABOUT THIS", "IT WAS SO CLOSE"],
        "love": ["THE MOST WHOLESOME MOMENT", "CHAT LOVED THIS", "THIS MADE MY DAY", "{S} IS TOO REAL FOR THIS",
                 "PROTECT {S} AT ALL COSTS", "THIS IS PURE", "WHOLESOME {S} MOMENT"],
        None: ["CHAT WENT CRAZY FOR THIS", "WAIT FOR IT...", "{S} WAS NOT READY", "WATCH TILL THE END",
               "YOU HAVE TO SEE THIS", "{S} MOMENT OF THE DAY", "THIS WENT VIRAL IN CHAT"],
    },
    "hinglish": {
        "hype": ["{S} PAGAL HO GAYA", "CHAT PAGAL HO GAYA", "YE MOMENT INSANE THA", "BHAI KYA SCENE THA",
                 "{S} KA REACTION DEKHO", "POORA CHAT KHADA HO GAYA", "ISKE LIYE HI DEKHTE HAI", "AAG LAGA DI",
                 "{S} NE GADAR MACHA DIYA", "STREAM KA SABSE LOUD MOMENT", "{GAME} MEIN BAWAAL HO GAYA",
                 "CHAT SAMBHAL NAHI PAYA"],
        "funny": ["HASTE HASTE MAR GAYE", "BHAI YE KYA THA", "CHAT KI HASI NAHI RUKI", "{S} KO BHI NAHI PATA THA",
                  "ROTE ROTE HAS PADE", "YE TIMING DEKHO", "{S} NE SACH ME YE BOLA", "BEST MOMENT OF THE DAY",
                  "CHAT ISKO KABHI NAHI BHOOLEGA", "{GAME} SE ZYADA FUNNY {S}", "KYA HI HO RAHA HAI"],
        "shock": ["BHAI YE KYA HO GAYA", "KISI NE SOCHA NAHI THA", "{S} SHOCK HO GAYA", "YE SACH ME HUA?!",
                  "{S} KI BOLTI BAND", "YE DEKH KE SAB CHUP", "AISA KAUN KARTA HAI", "{GAME} MEIN YE KYA DIKHA",
                  "TWIST KISI KO NAHI PATA THA", "{S} KA FACE DEKHO"],
        "sad": ["YE DARD ALAG HAI", "CHAT RO PADA", "AISA NAHI HONA THA", "{S} KE SAATH GALAT HUA",
                "ITNA PAAS AAKE...", "IS PE BAAT NAHI KARENGE"],
        "love": ["SABSE WHOLESOME MOMENT", "CHAT KO YE BAHUT PASAND AAYA", "DIL KHUSH HO GAYA",
                 "{S} DIL JEET LIYA", "YE MOMENT PURE HAI"],
        None: ["CHAT PAGAL HO GAYA", "END TAK DEKHNA", "{S} READY NAHI THA", "YE ZAROOR DEKHO",
               "AAJ KA SABSE BADA MOMENT"],
    },
}
SUBJECT_HOOKS = {   # {SUBJ} = what chat spammed (a name / thing), {W} = a reaction word chat spammed
    "en": ["CHAT SCREAMED {SUBJ}", "WHEN {SUBJ} SHOWED UP", "{SUBJ} BROKE THE CHAT",
           "{SUBJ}?! CHAT LOST IT", "EVERYONE TYPED {SUBJ}", "CHAT SPAMMED \"{W}\"", "\"{W}\" x1000 IN CHAT"],
    "hinglish": ["CHAT NE {SUBJ} {SUBJ} KAR DIYA", "{SUBJ} AAYA AUR CHAT PAGAL", "{SUBJ} NE CHAT TOD DIYA",
                 "SABNE {SUBJ} LIKHA", "CHAT MEIN SIRF \"{W}\""],
}
SPICY_HOOKS = {
    "en": ["THIS GOT NASTY", "{S} WAS DOWN BAD", "CHAT WAS NOT OKAY", "NOT SAFE FOR CHAT", "{S} COULDN'T LOOK AWAY",
           "WHY IS THIS IN {GAME}", "CHAT'S MIND WENT THERE", "THIS ESCALATED FAST"],
    "hinglish": ["YE TOH GANDA HO GAYA", "CHAT KI NIYAT KHARAB", "{S} KI NAZAR HI NAHI HATI", "YE {GAME} MEIN KYUN HAI",
                 "BACCHE MAT DEKHNA", "SCENE HI KUCH AUR THA"],
}
TITLES = {
    "en": ["{S} Wasn't Ready For This {E}", "{H} {E} | {S}", "Wait For {S}'s Reaction... {E}",
           "Chat Couldn't Believe This {E} | {S}", "{S} Saw Something Crazy In {GAME} {E}",
           "Nobody Expected This From {S} {E}", "{SUBJ} Made {S} Lose It {E}", "This {GAME} Moment Is Unreal {E}",
           "{S} Will Never Live This Down {E}", "Why Did {S} Do This?! {E}"],
    "hinglish": ["{S} Ka Reaction Dekho {E}", "{H} {E} | {S}", "Ye Dekh Ke Chat Pagal Ho Gaya {E} | {S}",
                 "{S} Ready Nahi Tha {E}", "{GAME} Mein Ye Kya Ho Gaya {E}", "{SUBJ} Aaya Aur {S} Pagal {E}",
                 "End Tak Dekhna {E} | {S}", "Kisi Ne Socha Nahi Tha {E} | {S}"],
}
EMOJI = {"hype": ["🔥", "😤", "⚡", "🚀", "🤯"], "funny": ["😂", "💀", "🤣", "😭"], "shock": ["😳", "🤯", "😱", "💀", "👀"],
         "sad": ["💔", "😢", "🥀"], "love": ["🥹", "❤️", "🫶"], None: ["🔥", "👀", "💀", "😳"]}
SPICY_EMOJI = ["🥵", "🍑", "💦", "👀", "😏", "🫦", "🔥"]

EMOTION_TAGS = {"hype": ["hype", "insane"], "funny": ["funny", "funnymoments"], "shock": ["shocking", "unexpected"],
                "sad": ["emotional"], "love": ["wholesome"], None: ["viral"]}
REACTION_WORDS = re.compile(
    r"\b(goal|what|no way|oh my god|omg|wtf|bro|bhai|let'?s go|yes|no+|wow|oh|kya|arre|chalo|holy|insane|sit down|"
    r"sheesh|clutch|ez|gg|run|jaldi)\b", re.IGNORECASE)
TITLE_STOP = {"live", "stream", "streaming", "reaction", "first", "day", "here", "welcome", "play", "plays", "playing",
              "the", "and", "with", "for", "you", "your", "this", "that", "from", "part", "episode", "ep", "full",
              "new", "today", "now", "is", "to", "of", "in", "on", "my", "vs", "ft", "feat", "stream1", "official"}
# chat words that are reactions, not subjects ("NIKO" is a subject, "W" / "LOL" are not)
CHAT_REACTIONS = {"w", "l", "lol", "lmao", "lmfao", "wtf", "omg", "bro", "yo", "ayo", "hi", "gg", "xd", "haha", "kek",
                  "no", "yes", "what", "ok", "lul", "ww", "www", "ll", "f", "rip", "nah", "yeah", "wow", "oh", "bruh",
                  "fr", "frfr", "real", "ez", "go", "pls", "play", "kya", "bhai", "arre", "hahaha", "sheesh", "fire",
                  "cap", "goat", "sus", "true", "facts", "same", "this", "him", "her", "noo", "yess", "yoo", "omggg",
                  "noob", "pro", "op", "lmaoo", "lool", "bhaii", "bhaiya", "woh", "yeh", "ye", "wo", "hai", "nahi",
                  "haan", "han", "kya", "abe", "oye", "ok", "okay", "hello", "hey", "first", "nice", "good", "bad"}
# everyday words chat types that are not "who/what is on screen" (a subject must be a name or a thing)
COMMON_WORDS = {"sleep", "slep", "play", "save", "run", "stop", "call", "come", "wait", "look", "watch", "help", "leave",
                "jump", "kill", "die", "dead", "win", "lose", "lost", "back", "home", "club", "car", "money", "time",
                "game", "stream", "chat", "here", "there", "now", "again", "more", "less", "please", "bye", "hello",
                "thanks", "love", "hate", "hit", "shoot", "drive", "eat", "food", "uninstall", "restart", "pause",
                "sit", "down", "up", "out", "in", "on", "off", "yes", "no", "all", "do", "it", "go", "repair", "fix"}
# reaction words worth quoting in a hook ('CHAT SPAMMED "WTF"'); pronouns/fillers like "WOH" are not
QUOTABLE_REACTIONS = {"wtf", "lol", "lmao", "lmfao", "omg", "w", "l", "noob", "gg", "rip", "ayo", "bruh", "sheesh",
                      "kekw", "no", "yes", "goat", "ez", "f", "nah", "pro", "op", "insane", "fire"}
# a subject phrase with a pronoun ("I WAS HERE", "WE WIN") is a chat chant, not a subject
PRONOUNS = {"i", "me", "my", "we", "us", "our", "you", "u", "your", "he", "she", "they", "it", "im", "i'm"}
# profanity: normal hooks/titles never use it; spicy allows the MILD list only. STRONG is never used.
MILD_SWEAR = re.compile(r"\b(ass|damn|hell|crap|sexy|horny|thicc|thick)\b", re.IGNORECASE)
STRONG_SWEAR = re.compile(
    r"f+u+c+k|\bfk\b|\bfck|sh[i1]t|b[i1]tch|\bdick|pussy|\bcunt|\bwh[o0]re|\bslut|"
    r"chod|chut|\blund|lavd|lawd|gaand|gand\b|bhosd|bhosad|madarch|maderch|behench|bhench|\bmc\b|\bbc\b|"
    r"randi|muth|\blode\b|laude|harami|kamina|tatt?[ie]", re.IGNORECASE)
# viewer comments that talk TO the streamer / about the commenter are not hooks
COMMENT_NOISE = re.compile(
    r"\b(love (you|u)|i love|been here|here for|minutes?|hours?|mod|pin|subscribe|sub\b|notification|first\b|"
    r"hi |hello|who('?s)? (here|watching)|anyone|didn'?t made|make me|my (name|bday|birthday)|watching from)\b",
    re.IGNORECASE)
GAMES = re.compile(r"\b(gta\s*(?:vi|v|6|5|iv|4)|minecraft|fortnite|valorant|bgmi|pubg|free\s*fire|fifa|ea\s*fc\s*\d*|"
                   r"roblox|warzone|call of duty|cod|apex|elden ring|real madrid|barcelona|laliga|la liga|ipl|"
                   r"premier league|champions league|cricket|chess|among us|fall guys|rocket league|cs2|"
                   r"counter[- ]strike|league of legends|dota\s*2?|red dead|rdr\s*2)\b", re.IGNORECASE)
SLURS = re.compile(r"n[i1!]gg|f[a@]gg?ot|retard|tranny|\bk[i1]ke\b|chink", re.IGNORECASE)
_ROMAN = {"VI": "6", "V": "5", "IV": "4"}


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
    t = re.sub(r"\s+", " ", best[1]).upper().rstrip(".,;:")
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


# titles / hooks that fit any clip: they tell the viewer nothing about what happens
GENERIC = re.compile(
    r"ka (\w+ )?reaction|ko bhi nahi pata|pagal ho gaya|ready nahi tha|end tak dekhna|"
    r"was(n't| not) ready|wait for|watch till|got (totally |completely )?confused|"
    r"something (very )?unexpected|itna paas aake|kisi ne socha|aisa nahi hona|ye kya (ho gaya|tha)|"
    r"will never live this|couldn't believe|nobody expected|reacts? to (this|the) moment|you have to see",
    re.IGNORECASE)
SPAM_TAGS = {"youtube", "instagram", "viral", "trending", "explore", "memes", "fyp", "foryou", "reels", "shorts",
             "youtubeshorts", "ytshorts", "video"}
MAX_TAGS = 4          # plus #shorts / #reels
IG_MAX = 5            # Instagram's announced limit of hashtags on one post


def is_generic(text: str) -> bool:
    return bool(GENERIC.search(text or ""))


def weak_title(title: str, used: list[str]) -> str:
    """Why this title shouldn't be posted without a look ("" = fine)."""
    core = re.sub(r"#\w+", " ", title or "")
    if is_generic(core):
        return "The title is generic: it doesn't say what happens in the clip"
    if any(similarity(core, re.sub(r"#\w+", " ", u)) >= 0.8 for u in used):
        return "The title is almost the same as one already used on this channel"
    return ""


def pick_tags(tags: list[str], limit: int = MAX_TAGS) -> list[str]:
    """A few real hashtags: no repeats, none of the ones that fit every video."""
    return [t for t in dict.fromkeys(tags) if t and t not in SPAM_TAGS][:limit]


_HASHTAG = re.compile(r"#(\w*[^\W\d_]\w*)")       # needs a letter: "#1" is not a hashtag


def strip_hashtags(text: str) -> str:
    """For titles and caption lines: hashtags go on the hashtag line only, so none appears twice. One at the
    end is removed; one used as a word inside the sentence keeps the word."""
    def word(m):
        rest = _HASHTAG.sub("", m.string[m.end():])
        return m.group(1) if any(c.isalnum() for c in rest) else ""
    return re.sub(r"\s+", " ", _HASHTAG.sub(word, text or "")).strip()


def platform_tags(first: str, fixed: list[str], auto: list[str], never: list[str]) -> list[str]:
    """One platform's hashtags: #shorts / #reels (first), the user's fixed ones exactly as typed, then tags
    for this clip while there is room. On Instagram, #reels makes room when the fixed ones fill the limit."""
    fixed = [t for t in dict.fromkeys(fixed) if t != first and t not in never]
    extra = [t for t in pick_tags(auto, len(auto)) if t not in fixed and t not in never]
    tags = fixed + extra[:max(0, MAX_TAGS - len(fixed))]
    if first == "reels" and len(tags) >= IG_MAX:
        return tags[:IG_MAX]
    return ([] if first in never else [first]) + tags


# ------------------------------------------------------------------------------------------ helpers
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿️‍]")


def has_emoji(text: str) -> bool:
    return bool(_EMOJI_RE.search(text or ""))


def _squash(word: str) -> str:
    """NIKOOOOO -> NIKO, AYOOOOO -> AYO (3+ repeats -> 1)."""
    return re.sub(r"(.)\1{2,}", r"\1", word)


def game_name(title: str | None) -> str | None:
    m = GAMES.search(title or "")
    if not m:
        return None
    g = re.sub(r"\s+", " ", m.group(1)).upper()
    parts = g.split(" ")
    if len(parts) == 2 and parts[1] in _ROMAN and parts[0] == "GTA":
        g = f"GTA {_ROMAN[parts[1]]}"
    return g.replace("LA LIGA", "LALIGA")


def chat_subject(top_chat: list[dict] | None) -> tuple[str | None, str | None, int]:
    """(subject, reaction word, how many times the subject was typed) from what chat spammed.
    NIKO x52 -> subject 'NIKO'; WTF x44 -> word 'WTF'. Everyday words, pronoun chants and insults are skipped."""
    counts: dict[str, int] = {}
    for m in top_chat or []:
        t = _squash(str(m.get("text", "")).strip())
        if not t or "http" in t.lower() or "@" in t or len(t) > 24 or SLURS.search(t) or STRONG_SWEAR.search(t):
            continue
        counts[t.upper()] = counts.get(t.upper(), 0) + int(m.get("count", 1))
    subj, word, n = None, None, 0
    for t, c in sorted(counts.items(), key=lambda x: -x[1]):
        letters = re.sub(r"[^A-Za-z]", "", t)
        words = [w.lower() for w in re.findall(r"[A-Za-z']+", t)]
        if t.lower() in CHAT_REACTIONS or letters.lower() in CHAT_REACTIONS:
            if word is None and letters.lower() in QUOTABLE_REACTIONS and len(letters) >= 2:
                word = letters.upper()
            continue
        if subj is None and len(letters) >= 3 and 1 <= len(words) <= 3 and not has_emoji(t) \
                and re.fullmatch(r"[A-Za-z' \-]+", t) \
                and not any(w in PRONOUNS or w in CHAT_REACTIONS for w in words) \
                and not all(w in COMMON_WORDS for w in words):
            subj, n = t, c
    return subj, word, n


_EMOJI_RUN = re.compile(r"((?:[\U0001F000-\U0001FAFF☀-➿❤]️?))(\s*\1)+")


def comment_hooks(comments: list[dict] | None) -> list[tuple[str, float]]:
    """Viewer comments at this moment, cleaned to a hook: '1:41:16 \\nDihhh reveal ☠️' -> 'DIHHH REVEAL ☠️'.
    Comments talking TO the streamer ("love you", "pin me", "been here 50 minutes") are skipped."""
    out = []
    for c in comments or []:
        t = str(c.get("text", ""))
        t = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", t)           # timestamps
        t = re.sub(r"https?://\S+|@\S+|#\S+", " ", t)
        t = _EMOJI_RUN.sub(lambda m: m.group(1) * 2, t)               # 😂😂😂😂😂 -> 😂😂
        t = re.sub(r"\s+", " ", t).strip(" -:|,.")
        words = t.split()
        letters = re.sub(r"[^A-Za-zऀ-ॿ]", "", t)
        if not (2 <= len(words) <= 6) or len(t) > 42 or len(letters) < 3 or SLURS.search(t) or COMMENT_NOISE.search(t):
            continue
        likes = int(c.get("likes", 0) or 0)
        out.append((t.upper(), 2.4 + 0.8 * math.log1p(likes)))
    return out


def clean_ok(text: str, spicy: bool) -> bool:
    """Normal hooks/titles carry no swearing; spicy ones may use the mild list. Strong swearing never."""
    if STRONG_SWEAR.search(text) or SLURS.search(text):
        return False
    return spicy or not MILD_SWEAR.search(text)


_WORD = re.compile(r"[a-z0-9']+")
_SIM_STOP = {"the", "a", "an", "of", "for", "this", "is", "it", "to", "in", "and", "was", "ka", "ki", "ke", "hai", "ho"}


def _words(s: str) -> set:
    return {w for w in _WORD.findall((s or "").lower()) if len(w) > 1 and w not in _SIM_STOP}


def similarity(a: str, b: str) -> float:
    A, B = _words(a), _words(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def _emojis(rnd: random.Random, emotion: str | None, spicy: bool, n: int = 2) -> str:
    pool = SPICY_EMOJI if spicy else EMOJI.get(emotion, EMOJI[None])
    picks = rnd.sample(pool, k=min(n, len(pool)))
    return "".join(picks)


# ------------------------------------------------------------------------------------------ history
_HIST_FILE = DATA / "text_history.json"
_hist_lock = threading.Lock()


def _hist_all() -> dict:
    try:
        return json.loads(_HIST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def history(channel: str | None, exclude: str | None = None) -> list[str]:
    """Hooks and titles already used on this channel (newest last), except the ones of clip `exclude`."""
    items = _hist_all().get(channel or "_", [])
    return [x for it in items if it.get("k") != exclude for x in (it.get("hook"), it.get("title")) if x]


def remember(channel: str | None, clip_id: str, hook: str | None, title: str | None, keep: int = 300) -> None:
    with _hist_lock:
        data = _hist_all()
        items = [it for it in data.get(channel or "_", []) if it.get("k") != clip_id]
        items.append({"k": clip_id, "hook": hook or "", "title": title or ""})
        data[channel or "_"] = items[-keep:]
        _HIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        _HIST_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------------------------------ build
def _pick(cands: list[tuple[str, float, str]], used: list[str], rnd: random.Random, n: int):
    """Best-scoring candidates that are unlike `used` and unlike each other."""
    scored = []
    for text, base, src in cands:
        sim = max((similarity(text, u) for u in used), default=0.0)
        scored.append((base - 4.0 * sim + rnd.uniform(0, 0.9), text, src))
    scored.sort(reverse=True)
    out: list[tuple[str, str]] = []
    for _, text, src in scored:
        if all(similarity(text, o) < 0.6 for o, _ in out) and text not in (o for o, _ in out):
            out.append((text, src))
        if len(out) >= n:
            break
    return out


def build(clip: dict, video: dict, transcript: dict | None, seed: int | None = None, spicy: bool = False,
          used: list[str] | None = None) -> dict:
    """Texts for one clip. clip: StreamClipper clip (top_chat, comments, speech_cues, cause...);
    video: {title, channel, id, webpage_url}; used: hooks/titles already used on this channel."""
    rnd = random.Random(seed if seed is not None else int(float(clip.get("start", 0)) * 10) + (7 if spicy else 0))
    lang = "hinglish" if (transcript or {}).get("mode") == "hinglish" else "en"
    emo = clip.get("dominant")
    name = _clean_name(video.get("channel"))
    S = name.upper()
    game = game_name(video.get("title"))
    subj, word, subj_n = chat_subject(clip.get("top_chat"))
    if subj and (subj.lower() in name.lower() or name.lower() in subj.lower()):
        subj = None                                    # chat typing the streamer's own name is not a subject
    title_subj = subj if subj and subj_n >= 15 else None   # a title only names what chat really spammed
    cause = float(clip["cause"]) - float(clip["start"]) if clip.get("cause") is not None else None
    used = list(used or [])

    def fill(t: str) -> str | None:
        if ("{GAME}" in t and not game) or ("{SUBJ}" in t and not subj) or ("{W}" in t and not word):
            return None
        return t.format(S=S, GAME=game or "", SUBJ=subj or "", W=word or "")

    # ---- hook candidates: (text, score, source)
    cands: list[tuple[str, float, str]] = []
    for t, sc in comment_hooks(clip.get("comments")):
        cands.append((t, sc, "viewer comment"))
    quote = quote_hook((transcript or {}).get("segments") or [], cause)
    if quote:
        cands.append((quote, 3.4, "streamer quote"))
    for cue in clip.get("speech_cues") or []:
        txt = str(cue.get("text", "")).strip()
        if 2 <= len(txt.split()) <= 6 and len({w.lower().strip(",.!?") for w in txt.split()}) > 1:
            cands.append((txt.upper().rstrip(".") + ("" if txt.endswith(("!", "?")) else "!"), 2.6, "streamer quote"))
    for t in SUBJECT_HOOKS[lang]:
        f = fill(t)
        if f:
            cands.append((f, 2.8, "chat"))
    pool = HOOKS[lang].get(emo) or HOOKS[lang][None]
    for t in pool + HOOKS[lang][None]:
        f = fill(t)
        if f:
            cands.append((f, 1.5, "template"))
    if spicy:
        for t in SPICY_HOOKS[lang]:
            f = fill(t)
            if f:
                cands.append((f, 3.2, "spicy template"))
    cands = [c for c in cands if clean_ok(c[0], spicy) and len(c[0]) <= 48]
    picked = _pick(cands, used, rnd, 5)
    options = [(t if has_emoji(t) else f"{t} {_emojis(rnd, emo, spicy)}", src) for t, src in picked]
    hook, hook_source = options[0] if options else (f"{S} {_emojis(rnd, emo, spicy)}", "template")

    # ---- clickbait title (YouTube): different words from the hook where possible
    core = re.sub(r"\s+", " ", _EMOJI_RE.sub("", hook)).strip()
    H = string.capwords(core.lower()).rstrip("!?.") or name
    tcands = []
    for t in TITLES[lang]:
        if ("{GAME}" in t and not game) or ("{SUBJ}" in t and not title_subj):
            continue
        nice_game = (game if re.match(r"^(GTA|IPL|COD|BGMI|PUBG|FIFA|EA FC|CS2|RDR|DOTA)\b", game)
                     else game.title()) if game else ""                                         # GTA 6, Real Madrid
        txt = t.format(S=name, H=H, GAME=nice_game,
                       SUBJ=(title_subj or "").title(), E=_emojis(rnd, emo, spicy, n=1))
        if clean_ok(txt, spicy):
            tcands.append((txt, 2.0 if "{H}" not in t else 1.6, "template"))
    tpick = _pick(tcands, used + [hook], rnd, 3)
    title = tpick[0][0] if tpick else f"{H} | {name}"
    if len(title) > 90:
        title = title[:87].rstrip() + "..."

    tags = pick_tags(hashtags(video.get("title") or "", video.get("channel"), emo))
    pretty = " ".join(f"#{t}" for t in tags)
    url = video.get("webpage_url") or f"https://www.youtube.com/watch?v={video.get('id')}"
    credit = f"Clipped from {video.get('channel') or 'the'} live stream: {url}&t={int(clip['start'])}s"
    yt_desc = "\n".join([title, "", credit, "", f"#shorts {pretty}"])
    ig_first = tpick[1][0] if len(tpick) > 1 else title       # a second, different line for Instagram
    ig_caption = "\n".join([ig_first, "", f"🎥 {video.get('channel') or ''} (link in bio / full stream on YouTube)", "",
                            f"#reels {pretty}"])
    return {"hook": hook, "hook_source": hook_source, "hook_options": [t for t, _ in options],
            "hook_sources": {t: {"by": src} for t, src in options},
            "yt_title": title, "yt_description": yt_desc, "ig_caption": ig_caption,
            "hashtags": ["shorts"] + tags, "language": lang, "spicy": bool(spicy),
            "context": {"chat_subject": subj, "chat_word": word, "game": game}}
