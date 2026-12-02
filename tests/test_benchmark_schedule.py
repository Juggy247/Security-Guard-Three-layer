from types import SimpleNamespace

import pytest

from scripts.benchmark_train import batch_indices, decay_groups, lr_factor


def test_the_learning_rate_rises_linearly_during_warmup_to_its_full_value():
    assert [lr_factor(s, 100, 0.1) for s in (0, 5, 10)] == [0.0, 0.5, 1.0]


def test_after_warmup_it_falls_linearly_to_zero():
    assert lr_factor(55, 100, 0.1) == pytest.approx(0.5)
    assert lr_factor(100, 100, 0.1) == 0.0


def test_it_stays_at_zero_if_training_goes_past_the_planned_steps():
    assert lr_factor(150, 100, 0.1) == 0.0


def test_without_warmup_it_starts_at_the_full_value():
    assert lr_factor(0, 100, 0.0) == 1.0


def test_warmup_is_rounded_up_to_whole_steps():
    assert lr_factor(87, 864, 0.1) == 1.0 and lr_factor(86, 864, 0.1) < 1.0     # 86.4 steps -> 87


def test_every_row_is_in_exactly_one_batch_and_only_the_last_batch_is_short():
    batches = batch_indices(10, 4, seed=0, epoch=1)
    assert [len(b) for b in batches] == [4, 4, 2]
    assert sorted(i for b in batches for i in b) == list(range(10))


def test_the_same_seed_and_epoch_give_the_same_order():
    assert batch_indices(50, 16, seed=3, epoch=2) == batch_indices(50, 16, seed=3, epoch=2)


def test_another_epoch_or_another_seed_gives_another_order():
    base = batch_indices(50, 16, seed=3, epoch=2)
    assert batch_indices(50, 16, seed=3, epoch=3) != base
    assert batch_indices(50, 16, seed=4, epoch=2) != base


def test_the_number_of_batches_is_the_rounded_up_division():
    assert len(batch_indices(2296, 16, seed=0, epoch=1)) == 144


def test_weights_get_weight_decay_but_biases_and_norm_weights_do_not():
    p = lambda ndim: SimpleNamespace(ndim=ndim)
    named = [("encoder.layer.0.attention.weight", p(2)), ("encoder.layer.0.attention.bias", p(1)),
             ("encoder.LayerNorm.weight", p(1)), ("classifier.weight", p(2))]
    decay, no_decay = decay_groups(named)
    assert [x is named[i][1] for x, i in zip(decay, (0, 3))] == [True, True] and len(decay) == 2
    assert [x is named[i][1] for x, i in zip(no_decay, (1, 2))] == [True, True] and len(no_decay) == 2
