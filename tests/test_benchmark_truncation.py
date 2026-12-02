from scripts.benchmark_train import count_truncated


def words(text):
    return len(text.split())


ROWS = [{"prompt": "one two three"}, {"prompt": "one two three four five"}, {"prompt": "one"}, {"prompt": "a b c d e f g"}]


def test_a_row_is_truncated_when_it_has_more_content_tokens_than_the_window():
    assert count_truncated(words, ROWS, window=4) == 2


def test_a_row_that_exactly_fills_the_window_is_not_truncated():
    assert count_truncated(words, ROWS, window=7) == 0
    assert count_truncated(words, ROWS, window=6) == 1


def test_no_rows_means_no_truncation():
    assert count_truncated(words, [], window=4) == 0
