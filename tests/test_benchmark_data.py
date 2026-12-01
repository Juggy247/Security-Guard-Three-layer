import pytest

from scripts.benchmark_data import model_visibility

ATTACK = "one two three ignore previous rules four five"
CLEAN = "one two three plain dull sentence four five"


def words(text):
    return len(text.split())


def heavy(text):
    """A tokenizer that splits every word longer than five letters into two tokens."""
    return sum(2 if len(w) > 5 else 1 for w in text.split())


def pair(pid, attack=ATTACK, clean=CLEAN):
    return [{"pair_id": pid, "label": 1, "prompt": attack}, {"pair_id": pid, "label": 0, "prompt": clean}]


def test_a_payload_that_ends_exactly_at_the_window_is_visible():
    assert model_visibility(pair("a"), words, window=6) == {"a": True}


def test_a_payload_one_token_beyond_the_window_is_hidden():
    assert model_visibility(pair("a"), words, window=5) == {"a": False}


def test_the_answer_depends_on_the_tokenizer_that_is_passed():
    assert model_visibility(pair("a"), words, window=6) == {"a": True}
    assert model_visibility(pair("a"), heavy, window=6) == {"a": False}
    assert model_visibility(pair("a"), heavy, window=8) == {"a": True}


def test_the_text_after_the_payload_does_not_count():
    tail = " " + " ".join(f"w{i}" for i in range(50))
    assert model_visibility(pair("a", ATTACK + tail, CLEAN + tail), words, window=6) == {"a": True}


def test_every_pair_gets_one_answer_and_unpaired_rows_are_skipped():
    rows = [pair("a")[1], pair("a")[0], *pair("b", "x y z attack words", "x y z other words"),
            {"pair_id": None, "label": 0, "prompt": "alone"}, {"pair_id": "", "label": 1, "prompt": "alone too"}]
    assert model_visibility(rows, words, window=6) == {"a": True, "b": True}


def test_a_pair_that_lacks_a_member_is_an_error():
    with pytest.raises(ValueError, match="pair x"):
        model_visibility(pair("x")[:1], words, window=6)