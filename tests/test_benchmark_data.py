import pytest

from scripts.benchmark_data import apply_visibility, model_visibility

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

def row(pid, label, text="t"):
    return {"pair_id": pid, "label": label, "prompt": text}


ROWS = [row("a", 1), row("a", 0), row(None, 0, "alone"), row("b", 1), row("b", 0), row("", 1, "alone too")]


def test_every_row_gets_the_flag_of_its_pair_and_unpaired_rows_get_none():
    out, _ = apply_visibility(ROWS, {"a": True, "b": False}, drop_hidden=False)
    assert [r["visible_model"] for r in out] == [True, True, None, False, False, None]


def test_hidden_pairs_are_dropped_with_both_members_when_asked():
    out, _ = apply_visibility(ROWS, {"a": True, "b": False}, drop_hidden=True)
    assert [(r["pair_id"], r["label"]) for r in out] == [("a", 1), ("a", 0), (None, 0), ("", 1)]


def test_hidden_pairs_are_kept_and_flagged_when_not_dropping():
    out, dropped = apply_visibility(ROWS, {"a": True, "b": False}, drop_hidden=False)
    assert len(out) == len(ROWS) and dropped == 0


def test_the_count_is_in_pairs_not_rows():
    _, dropped = apply_visibility(ROWS, {"a": False, "b": False}, drop_hidden=True)
    assert dropped == 2


def test_the_input_rows_are_not_changed():
    apply_visibility(ROWS, {"a": True, "b": False}, drop_hidden=True)
    assert all("visible_model" not in r for r in ROWS)


def test_a_pair_without_a_flag_is_an_error():
    with pytest.raises(ValueError, match="pair q"):
        apply_visibility([row("q", 1), row("q", 0)], {"a": True}, drop_hidden=False)
