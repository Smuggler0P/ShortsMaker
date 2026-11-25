"""Word-by-word captions for Shorts / Reels.

Language rule (decided with the user):
  * English streamer            -> English captions
  * Hindi / other Indian langs  -> Hinglish in Roman letters (how Indian chat & Insta actually write),
                                   NOT Devanagari and NOT an English translation.
    Trick: Whisper in "en" mode with a Roman-Hinglish prompt writes what was said in Roman
    script ("chalo vini, jaldi ball bhai") - tested much better than hi / translate.
  * anything else               -> the spoken language as Whisper writes it
Speed: temperature fallback off (screaming / repeated words otherwise trigger up to 5 re-decodes:
50 s -> 12 s for a 40 s clip), beam 5, small model, audio in memory.

Output: an ASS subtitle file (rendered by ffmpeg/libass): 1-3 words at a time, the word being
spoken highlighted in the clip's emotion colour with a small "pop".
"""
from __future__ import annotations

import re
import subprocess
import threading

import numpy as np

from tools import FFMPEG, FONTS, MODELS

INDIC = {"hi", "ur", "pa", "bn", "mr", "gu", "ta", "te", "kn", "ml", "ne", "or", "as", "sa"}
HINGLISH_PROMPT = ("haan bhai kya scene hai, chalo dekhte hai, arre yaar kya mara, bhai bhai bhai, "
                   "kya baat hai, chal jaldi")
MODEL_NAME = "small"

_model = None
_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8",
                              download_root=str(MODELS / "whisper"), cpu_threads=8)
    return _model


def load_audio(path: str, seek: float, dur: float) -> np.ndarray:
    cmd = [str(FFMPEG), "-loglevel", "error", "-ss", f"{max(0.0, seek):.3f}", "-i", path, "-t", f"{dur:.3f}",
           "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def transcribe(audio: np.ndarray, mode: str = "auto", hint_lang: str | None = None) -> dict:
    """mode: auto | en | hinglish | native. Returns {"lang", "mode", "words": [{w, s, e}], "text"}."""
    with _lock:
        m = _get_model()
        # the video's declared language (YouTube metadata) wins: game dialogue / music in the
        # audio often makes detection say "en" for a Hindi-speaking streamer
        lang = (hint_lang or "").split("-")[0] or None
        if lang is None:
            lang, _prob, _ = m.detect_language(audio[: 16000 * 30])
        if mode == "auto":
            mode = "en" if lang == "en" else ("hinglish" if lang in INDIC else "native")
        kw = dict(word_timestamps=True, vad_filter=False, beam_size=5, temperature=0.0,
                  condition_on_previous_text=False)
        if mode == "en":
            segs, _ = m.transcribe(audio, language="en", **kw)
        elif mode == "hinglish":
            segs, _ = m.transcribe(audio, language="en", initial_prompt=HINGLISH_PROMPT, **kw)
        else:
            segs, _ = m.transcribe(audio, language=lang, **kw)
        words = []
        sentences = []
        for s in segs:
            if s.text.strip():
                sentences.append({"s": round(float(s.start), 2), "e": round(float(s.end), 2), "text": s.text.strip()})
            for w in s.words or []:
                t = w.word.strip()
                if t:
                    words.append({"w": t, "s": round(float(w.start), 3), "e": round(float(w.end), 3)})
    words = clean_words(words)
    return {"lang": lang, "mode": mode, "words": words, "segments": sentences,
            "text": " ".join(w["w"] for w in words)}


def _key(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower())


def clean_words(words: list[dict], max_repeat: int = 3) -> list[dict]:
    """Whisper loops on repeated shouting ("vini" x40 for ~10 real ones): keep at most
    `max_repeat` identical words in a row, drop zero-length duplicates and junk tokens."""
    out: list[dict] = []
    run = 0
    for w in words:
        k = _key(w["w"])
        if not k:
            if out:                    # stray punctuation: attach to the previous word
                out[-1]["w"] += w["w"]
            continue
        same = out and _key(out[-1]["w"]) == k
        run = run + 1 if same else 1
        if same and (run > max_repeat or w["e"] - w["s"] < 0.05):
            out[-1]["e"] = max(out[-1]["e"], w["e"])
            continue
        out.append(dict(w))
    return out


def words_from_segments(segments: list[dict]) -> list[dict]:
    """Captions edited by hand: [{s, e, text}] -> words, timing spread over each line by word length."""
    words = []
    for seg in segments:
        toks = (seg.get("text") or "").split()
        s, e = float(seg["s"]), float(seg["e"])
        if not toks or e <= s:
            continue
        total = sum(len(t) + 1 for t in toks)
        t = s
        for tok in toks:
            d = (e - s) * (len(tok) + 1) / total
            words.append({"w": tok, "s": round(t, 3), "e": round(t + d, 3)})
            t += d
    return words


# --------------------------------------------------------------------------- #
# ASS subtitles
# --------------------------------------------------------------------------- #
EMOTION_COLORS = {          # highlight colour per clip emotion (RGB hex)
    "hype": "FFE600", "funny": "4CFF5A", "shock": "FF5A4C", "sad": "5AB4FF", "love": "FF6BC1",
    "clip": "FFE600", None: "FFE600",
}


def ass_color(rgb: str, alpha: int = 0) -> str:
    r, g, b = rgb[0:2], rgb[2:4], rgb[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _t(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def chunk_words(words: list[dict], max_words: int = 3, max_chars: int = 16, gap: float = 0.45) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        if cur and (len(cur) >= max_words or sum(len(x["w"]) + 1 for x in cur) + len(w["w"]) > max_chars
                    or w["s"] - cur[-1]["e"] > gap or cur[-1]["w"][-1:] in ".!?"):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


# ---- hook with emoji -------------------------------------------------------------------------------
# libass draws emoji from a fallback font as black outlines on their own baseline, so "SHOWER🥵💦" jumps
# around. A hook with emoji is drawn by Pillow instead (Windows' colour emoji font, centred on the text's
# cap height) and overlaid as a PNG.
EMOJI_FONT = r"C:\Windows\Fonts\seguiemj.ttf"
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\u2190-\u21FF\u3030\u303D\u3297\u3299]")
_JOIN = {"\u200d", "\ufe0f", "\ufe0e", "\u20e3"}


def has_emoji(text: str | None) -> bool:
    return bool(text) and bool(_EMOJI.search(text))


def _runs(token: str) -> list[tuple[bool, str]]:
    """'SHOWER🥵💦' -> [(False, 'SHOWER'), (True, '🥵💦')] (joiners/variation selectors stay with their emoji)."""
    out: list[tuple[bool, str]] = []
    for ch in token:
        emo = bool(_EMOJI.match(ch)) or (ch in _JOIN and bool(out) and out[-1][0])
        if out and out[-1][0] == emo:
            out[-1] = (emo, out[-1][1] + ch)
        else:
            out.append((emo, ch))
    return out


def render_hook_png(text: str, out_path, bg_hex: str = "FFE600", size: int = 86, max_w: int = 920,
                    pad: int = 22) -> tuple[int, int]:
    """Draw the hook like the ASS 'Hook' style (dark text on a coloured box per line, centred) with colour
    emoji. '|' forces a line break. Returns (width, height) of the PNG."""
    from PIL import Image, ImageDraw, ImageFont
    import os
    text = text.strip().upper()
    while True:
        tf = ImageFont.truetype(str(FONTS / "Poppins-ExtraBold.ttf"), size)
        ef = ImageFont.truetype(EMOJI_FONT, int(size * 0.88)) if os.path.exists(EMOJI_FONT) else tf
        space = tf.getlength(" ")
        gap = size * 0.06

        def clusters(s):          # one emoji + its joiners / variation selectors / skin tone
            out = []
            for ch in s:
                if out and (ch in _JOIN or "\U0001F3FB" <= ch <= "\U0001F3FF" or out[-1].endswith("‍")):
                    out[-1] += ch
                else:
                    out.append(ch)
            return out

        ink_cache = {}

        def ink(c):               # real painted bbox of a colour glyph (getbbox reports the whole em box)
            if c not in ink_cache:
                tmp = Image.new("RGBA", (size * 3, size * 3), (0, 0, 0, 0))
                ImageDraw.Draw(tmp).text((size, size), c, font=ef, embedded_color=True)
                bb = tmp.getbbox() or (size, size, size + size // 2, size + size // 2)
                ink_cache[c] = (bb[0] - size, bb[1] - size, bb[2] - size, bb[3] - size)
            return ink_cache[c]

        def emo_w(s):             # tight advance: the glyph's ink width, not the font's wide advance
            return sum((ink(c)[2] - ink(c)[0]) + gap for c in clusters(s)) - gap

        t_gap = size * 0.12       # between letters and an emoji glued to them ("SHOWER🥵")

        def width(tok):
            rs = _runs(tok)
            return sum(emo_w(s) if e and ef is not tf else tf.getlength(s) for e, s in rs) + t_gap * (len(rs) - 1)
        lines = []
        for src in text.split("|"):
            cur, cw = [], 0.0
            for tok in src.split():
                w = width(tok)
                if cur and cw + space + w > max_w - 2 * pad:
                    lines.append((cur, cw)); cur, cw = [tok], w
                else:
                    cw = w if not cur else cw + space + w
                    cur.append(tok)
            if cur:
                lines.append((cur, cw))
        if not lines:
            lines = [([""], 0.0)]
        if max(w for _, w in lines) <= max_w - 2 * pad or size <= 40:
            break
        size -= 6                       # one word too long for the width: shrink
    asc, desc = tf.getmetrics()
    line_h = asc + desc
    cap = tf.getbbox("H")
    cap_mid = (cap[1] + cap[3]) / 2
    W = int(max(w for _, w in lines) + 2 * pad)
    H = int(len(lines) * line_h + 2 * pad)
    r, g, b = int(bg_hex[0:2], 16), int(bg_hex[2:4], 16), int(bg_hex[4:6], 16)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (toks, lw) in enumerate(lines):
        top = pad + i * line_h
        x0 = (W - lw) / 2
        d.rectangle([x0 - pad, top - (pad if i == 0 else 0), x0 + lw + pad, top + line_h + (pad if i == len(lines) - 1 else 0)],
                    fill=(r, g, b, 255))
        x = x0
        for ti, tok in enumerate(toks):
            if ti:
                x += space
            for ri, (emo, s) in enumerate(_runs(tok)):
                if ri:
                    x += t_gap
                if emo and ef is not tf:
                    for c in clusters(s):
                        eb = ink(c)
                        d.text((x - eb[0], top + cap_mid - (eb[1] + eb[3]) / 2), c, font=ef, embedded_color=True)
                        x += (eb[2] - eb[0]) + gap
                    x -= gap
                else:
                    d.text((x, top), s, font=tf, fill=(17, 17, 17, 255))
                    x += tf.getlength(s)
    img.save(out_path)
    return W, H


def build_ass(words: list[dict], dur: float, style: dict) -> str:
    """style: caption_y, hook_y, hook (text), hook_secs, emotion, upper, font_size, hook_color."""
    hi = ass_color(EMOTION_COLORS.get(style.get("emotion"), "FFE600"))
    fs = int(style.get("font_size", 112))
    hook_bg = ass_color(style.get("hook_color") or EMOTION_COLORS.get(style.get("emotion"), "FFE600"))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "YCbCr Matrix: TV.709", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,Anton,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,1,0,1,8,4,5,50,50,0,1",
        f"Style: Hook,Poppins ExtraBold,{int(style.get("hook_size", 86))},&H00111111,&H00111111,{hook_bg},&H00000000,0,0,0,0,100,100,0,0,3,22,0,5,80,80,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    cx = 540
    cy = int(style.get("caption_y", 1400))
    upper = style.get("upper", True)
    chunks = chunk_words([w for w in words if w["s"] < dur], int(style.get("max_words", 3)))
    for ci, ch in enumerate(chunks):
        end = ch[-1]["e"] + 0.25
        if ci + 1 < len(chunks):
            end = min(end, chunks[ci + 1][0]["s"])
        end = min(end, dur)
        for wi, w in enumerate(ch):
            s = w["s"]
            e = ch[wi + 1]["s"] if wi + 1 < len(ch) else end
            if e <= s:
                continue
            parts = []
            for j, x in enumerate(ch):
                txt = _esc(x["w"].upper() if upper else x["w"])
                if j == wi:
                    parts.append(f"{{\\c{hi}\\t(0,80,\\fscx112\\fscy112)\\t(80,160,\\fscx100\\fscy100)}}{txt}{{\\r}}")
                else:
                    parts.append(txt)
            intro = "\\fad(60,0)" if wi == 0 else ""
            lines.append(f"Dialogue: 1,{_t(s)},{_t(e)},Cap,,0,0,0,,{{\\pos({cx},{cy}){intro}}}" + " ".join(parts))
    hook = (style.get("hook") or "").strip()
    if hook:
        hs = float(style.get("hook_secs", 3.5))
        hs = dur if hs <= 0 else min(hs, dur)
        hy = int(style.get("hook_y", 300))
        text = _esc(hook.upper()).replace("|", "\\N")
        lines.append(f"Dialogue: 2,{_t(0)},{_t(hs)},Hook,,0,0,0,,"
                     f"{{\\pos({cx},{hy})\\fscx70\\fscy70\\t(0,140,\\fscx104\\fscy104)\\t(140,220,\\fscx100\\fscy100)"
                     f"\\fad(0,200)}}{text}")
    return "\n".join(lines) + "\n"
