"""How a Short starts (tight window, teaser) and which texts are good enough to post unasked."""
import meta
import opening


def test_tight_window_starts_near_the_moment():
    assert opening.tight_window(100, 151, 115.2, 30) == (110.2, 140.2)
    assert opening.tight_window(100, 130, 102, 30) == (100, 130)          # already early
    s, e = opening.tight_window(100, 140, 138, 30)                        # moment near the end: not too short
    assert e == 140 and e - s == opening.MIN_LEN
    assert opening.tight_window(100, 190, 115, 0) == (110, 190)           # no length limit
    assert opening.tight_window(100, 130, None, 30) == (100, 130)
    assert opening.tight_window(100, 130, 500, 30) == (100, 130)


def test_teaser_and_caption_shift():
    words = [{"w": "no", "s": 5.4, "e": 5.9}, {"w": "way", "s": 6.0, "e": 6.4}]
    a, b = opening.teaser_window(5.0, 30, words)
    assert a == 5.35 and b - a == opening.TEASER_LEN
    assert opening.teaser_window(1.0, 30) is None and opening.teaser_window(5.0, 8) is None
    out = opening.shift_words(words, (a, b))
    assert [w["w"] for w in out] == ["no", "way", "no", "way"]
    assert out[0]["s"] == 0.05 and out[2]["s"] == 6.9
    assert opening.shift_words(words, None) == words


def test_generic_and_repeated_titles_are_weak():
    for t in ("CarryisLive Ka Reaction Dekho 👀 #shorts", "Carryislive Ko Bhi Nahi Pata Tha | CarryisLive",
              "CarryisLive Got Totally Confused During Stream 😂", "Wait For IShowSpeed's Reaction... 😂"):
        assert meta.weak_title(t, [])
    good = "CarryisLive Flips His Car With One Touch 😂 #shorts"
    assert meta.weak_title(good, []) == ""
    assert meta.weak_title(good, ["CarryisLive Flips His Car With One Touch"])
    assert meta.pick_tags(["youtube", "carryislive", "viral", "gta6", "gta6", "a", "b", "c"]) == \
        ["carryislive", "gta6", "a", "b"]
