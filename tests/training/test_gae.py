import pytest
import torch

from core.training import AdvantageEstimator


def test_gae_matches_hand_computed_values():
    estimator = AdvantageEstimator(gamma=0.5, gae_lambda=0.5)
    rewards   = torch.tensor([1.0, 1.0])
    values    = torch.tensor([0.5, 0.25])
    dones     = torch.tensor([0.0, 1.0])

    advantages, returns = estimator.estimate(rewards, values, dones)

    expected_last  = 1.0 - 0.25
    expected_first = (1.0 + 0.5 * 0.25 - 0.5) + 0.5 * 0.5 * expected_last

    assert advantages[1].item() == pytest.approx(expected_last)
    assert advantages[0].item() == pytest.approx(expected_first)
    assert torch.allclose(returns, advantages + values)


def test_undiscounted_monte_carlo_returns_are_the_rewards_to_go():
    estimator = AdvantageEstimator(gamma=1.0, gae_lambda=1.0)
    rewards   = torch.tensor([-0.5, -0.25, -1.0])
    values    = torch.tensor([3.0, -2.0, 0.5])
    dones     = torch.tensor([0.0, 0.0, 1.0])

    _, returns = estimator.estimate(rewards, values, dones)

    assert returns.tolist() == pytest.approx([-1.75, -1.25, -1.0])


def test_lambda_zero_gives_one_step_td_errors():
    estimator = AdvantageEstimator(gamma=1.0, gae_lambda=0.0)
    rewards   = torch.tensor([1.0, 2.0, 3.0])
    values    = torch.tensor([0.5, 0.25, 0.125])
    dones     = torch.tensor([0.0, 0.0, 1.0])

    advantages, _ = estimator.estimate(rewards, values, dones)

    assert advantages.tolist() == pytest.approx([1.0 + 0.25 - 0.5, 2.0 + 0.125 - 0.25, 3.0 - 0.125])


def test_nothing_flows_across_an_episode_boundary():
    estimator = AdvantageEstimator(gamma=1.0, gae_lambda=0.95)
    values    = torch.zeros(4)
    dones     = torch.tensor([0.0, 1.0, 0.0, 1.0])
    rewards   = torch.tensor([1.0, 1.0, 5.0, 5.0])
    changed   = torch.tensor([1.0, 1.0, 100.0, 100.0])

    first, _  = estimator.estimate(rewards, values, dones)
    second, _ = estimator.estimate(changed, values, dones)

    assert torch.allclose(first[:2], second[:2])


def test_a_two_episode_buffer_equals_the_episodes_estimated_apart():
    estimator = AdvantageEstimator(gamma=0.9, gae_lambda=0.8)
    rewards   = torch.tensor([1.0, 2.0, 4.0, 8.0, 3.0])
    values    = torch.tensor([0.5, 0.0, 1.0, 0.0, 2.0])
    dones     = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0])

    advantages, _ = estimator.estimate(rewards, values, dones)
    first, _      = estimator.estimate(rewards[:2], values[:2], dones[:2])
    second, _     = estimator.estimate(rewards[2:], values[2:], dones[2:])

    assert torch.allclose(advantages, torch.cat([first, second]))
