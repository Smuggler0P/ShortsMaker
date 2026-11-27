"""How a Short starts. Most viewers swipe in the first seconds, so the key moment must come early.

  * tight window: start LEAD seconds before the key moment and keep the Short short
  * teaser: ~1.5 s of the moment is played first, then the clip from its start

The key moment is StreamClipper's "cause" (stream seconds). Without it nothing is changed.
All other times here are seconds from the clip start.
"""
from __future__ import annotations

LEAD = 5.0            # seconds of build-up kept before the key moment
TAIL = 10.0           # seconds always kept after it (the reaction)
MIN_LEN = 15.0
TEASER_LEN = 1.5
TEASER_AFTER = 0.2    # the teaser starts just after the moment: that's where the reaction is
TEASER_FROM = 3.0     # a moment earlier than this already opens the Short: no teaser
TEASER_MIN_CLIP = 12.0


def tight_window(start: float, end: float, cause: float | None, max_len: float = 30.0) -> tuple[float, float]:
    """The part of [start, end] to use. Never wider than the input; max_len 0 = no length limit."""
    if cause is None or not start <= cause <= end:
        return start, end
    s = max(start, cause - LEAD)
    e = end
    if max_len > 0:
        e = min(e, max(s + max_len, cause + TAIL))
    if e - s < MIN_LEN:                       # too short now: give back build-up, then tail
        s = max(start, e - MIN_LEN)
        e = min(end, max(e, s + MIN_LEN))
    return round(s, 2), round(e, 2)


def teaser_window(cause: float | None, duration: float, words: list[dict] | None = None) -> tuple[float, float] | None:
    """(from, to) of the piece to play first, or None when a teaser would add nothing."""
    if cause is None or duration < TEASER_MIN_CLIP or not TEASER_FROM <= cause < duration:
        return None
    a = cause + TEASER_AFTER
    near = [w["s"] for w in words or [] if abs(w["s"] - a) <= 0.5]
    if near:                                  # start on a word, not in the middle of one
        a = min(near, key=lambda s: abs(s - a)) - 0.05
    a = max(0.0, min(a, duration - TEASER_LEN))
    return round(a, 2), round(a + TEASER_LEN, 2)


def shift_words(words: list[dict], teaser: tuple[float, float] | None) -> list[dict]:
    """Caption words on the finished Short's timeline: the teaser's words first, then all words, later."""
    if not teaser:
        return words
    a, b = teaser
    length = b - a
    head = [{**w, "s": round(max(0.0, w["s"] - a), 3), "e": round(min(length, w["e"] - a), 3)}
            for w in words if w["e"] > a + 0.05 and w["s"] < b - 0.05]
    return head + [{**w, "s": round(w["s"] + length, 3), "e": round(w["e"] + length, 3)} for w in words]
