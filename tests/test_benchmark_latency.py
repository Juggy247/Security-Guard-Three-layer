import pytest

from scripts.benchmark_latency import measure, run_rounds, sample_prompts, summarize


def test_summarize_gives_median_p95_mean_sd_and_extremes():
    out = summarize([1, 2, 3, 4, 100])
    assert out == {"n": 5, "median": 3, "p95": pytest.approx(80.8), "mean": 22, "sd": pytest.approx(43.6177), "min": 1, "max": 100}


def test_summarize_gives_no_sd_for_a_single_measurement():
    assert summarize([7])["sd"] is None


def test_summarize_does_not_depend_on_the_order_and_handles_an_even_count():
    assert summarize([4, 1, 3, 2])["median"] == 2.5


def test_summarize_refuses_no_measurements():
    with pytest.raises(ValueError, match="no measurements"):
        summarize([])


def test_measure_returns_the_milliseconds_of_each_call_and_leaves_out_the_warm_up():
    ticks = iter([0.0, 0.001, 1.0, 1.003, 2.0, 2.006])      # three timed calls: 1, 3 and 6 ms
    calls = []
    times = measure(calls.append, ["a", "b", "c"], warmup=2, clock=lambda: next(ticks))
    assert times == pytest.approx([1.0, 3.0, 6.0])
    assert calls == ["a", "b", "a", "b", "c"]               # the first two texts once more, not timed


def test_measure_cycles_through_the_texts_when_the_warm_up_is_longer_than_the_list():
    calls = []
    measure(calls.append, ["a", "b"], warmup=3, clock=iter([0.0, 1.0, 1.0, 2.0]).__next__)
    assert calls == ["a", "b", "a", "a", "b"]


ROWS = [{"row": i, "prompt": f"p{i}"} for i in range(50)]


def test_the_sample_is_the_same_for_the_same_seed_and_differs_for_another_seed():
    first = sample_prompts(ROWS, 10, seed=0)
    assert first == sample_prompts(ROWS, 10, seed=0)
    assert first != sample_prompts(ROWS, 10, seed=1)
    assert len(first) == 10 and len({r["row"] for r in first}) == 10      # no prompt twice


def test_the_sample_does_not_change_when_the_rows_are_given_in_another_order():
    assert sample_prompts(ROWS, 10, seed=0) == sample_prompts(list(reversed(ROWS)), 10, seed=0)


def test_the_sample_refuses_more_prompts_than_there_are():
    with pytest.raises(ValueError, match="only 50 prompts"):
        sample_prompts(ROWS, 51, seed=0)


def test_rounds_visit_every_model_in_every_round_each_warmed_up_before_it_is_timed():
    calls = []
    predictors = {"A": lambda t: calls.append(("A", t)), "B": lambda t: calls.append(("B", t))}
    ticks = iter(range(100))
    out = run_rounds(predictors, ["x", "y"], rounds=2, warmup=1, clock=lambda: next(ticks) / 1000)
    assert calls == [("A", "x"), ("A", "x"), ("A", "y"), ("B", "x"), ("B", "x"), ("B", "y")] * 2
    assert list(out) == ["A", "B"]
    assert [len(r) for r in out["A"]] == [2, 2] and [len(r) for r in out["B"]] == [2, 2]
