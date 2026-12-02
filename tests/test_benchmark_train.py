import pytest

from scripts.benchmark_train import best_epoch, should_stop


def test_the_epoch_with_the_best_validation_f1_is_chosen_counting_from_one():
    assert best_epoch([0.80, 0.90, 0.85]) == 2


def test_a_tie_goes_to_the_earlier_epoch():
    assert best_epoch([0.90, 0.90, 0.80]) == 1


def test_an_epoch_without_a_defined_f1_is_skipped():
    assert best_epoch([None, 0.5, 0.4]) == 2


def test_no_defined_f1_at_all_is_an_error():
    for scores in ([], [None, None]):
        with pytest.raises(ValueError, match="no epoch"):
            best_epoch(scores)


def test_training_goes_on_while_the_last_epoch_is_the_best():
    assert not should_stop([0.8, 0.9], patience=2)


def test_training_stops_when_the_best_epoch_is_patience_epochs_back():
    assert not should_stop([0.9, 0.8], patience=2)
    assert should_stop([0.9, 0.8, 0.7], patience=2)


def test_an_epoch_that_only_ties_the_best_is_not_an_improvement():
    assert should_stop([0.9, 0.9, 0.9], patience=2)


def test_patience_must_be_at_least_one():
    with pytest.raises(ValueError, match="patience"):
        should_stop([0.9], patience=0)
