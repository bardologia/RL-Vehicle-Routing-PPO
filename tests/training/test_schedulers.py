import pytest
import torch

from core.training import EntropyScheduler, EpochEarlyStopping, LRScheduler


def build_optimizer(*lrs):
    groups = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    return torch.optim.SGD(groups)


def test_lr_scheduler_captures_the_peak_of_every_group():
    scheduler = LRScheduler(build_optimizer(1.0, 0.5), warmup_steps=10, total_steps=100, lr_min=0.01)

    assert scheduler.peaks == [1.0, 0.5]


def test_lr_warmup_starts_at_ten_percent_and_rises_linearly():
    scheduler = LRScheduler(build_optimizer(1.0), warmup_steps=10, total_steps=100, lr_min=0.01)

    assert scheduler.apply(0) == pytest.approx(0.1)
    assert scheduler.apply(5) == pytest.approx(0.1 + 0.9 * 0.5)


def test_lr_reaches_the_peak_at_the_end_of_warmup_and_the_floor_at_the_last_update():
    scheduler = LRScheduler(build_optimizer(1.0), warmup_steps=10, total_steps=100, lr_min=0.01)

    assert scheduler.apply(10) == pytest.approx(1.0)
    assert scheduler.apply(99) == pytest.approx(0.01)
    assert scheduler.apply(500) == pytest.approx(0.01)


def test_lr_decays_monotonically_after_warmup():
    scheduler = LRScheduler(build_optimizer(1.0), warmup_steps=10, total_steps=100, lr_min=0.01)
    rates     = [scheduler.apply(step) for step in range(10, 100)]

    assert all(later <= earlier + 1e-12 for earlier, later in zip(rates, rates[1:]))


def test_lr_apply_sets_every_group_from_its_own_peak():
    optimizer = build_optimizer(1.0, 0.5)
    scheduler = LRScheduler(optimizer, warmup_steps=10, total_steps=100, lr_min=0.0)

    scheduler.apply(0)

    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.1, 0.05])


def test_lr_scheduler_survives_zero_warmup_and_a_single_update():
    scheduler = LRScheduler(build_optimizer(1.0), warmup_steps=0, total_steps=1, lr_min=0.01)

    assert scheduler.apply(0) == pytest.approx(0.1)


def test_entropy_anneals_linearly_then_holds():
    scheduler = EntropyScheduler(start_coef=0.02, end_coef=0.001, anneal_steps=10)

    assert scheduler.coef(0) == pytest.approx(0.02)
    assert scheduler.coef(5) == pytest.approx(0.0105)
    assert scheduler.coef(10) == pytest.approx(0.001)
    assert scheduler.coef(50) == pytest.approx(0.001)


def test_early_stopping_triggers_strictly_above_threshold():
    stopper = EpochEarlyStopping(threshold=0.015)

    assert stopper.should_stop(0.016) is True
    assert stopper.should_stop(0.015) is False
    assert stopper.should_stop(0.014) is False
