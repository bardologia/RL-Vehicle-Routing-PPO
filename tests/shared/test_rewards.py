import pytest

from core.shared    import RewardCalculator, RoutingState
from tests.conftest import make_jobs, make_route, make_vehicles


def test_step_reward_is_scaled_cost_growth_minus_the_penalty_when_unfitted(cpu_config):
    cpu_config.reward.cost_scale_seconds = 1800.0
    cpu_config.reward.unassigned_penalty = 3.0
    reward = RewardCalculator(cpu_config.reward)

    assert reward.step(900, fitted=True) == pytest.approx(-0.5)
    assert reward.step(-180, fitted=True) == pytest.approx(0.1)
    assert reward.step(0, fitted=False) == pytest.approx(-3.0)


def test_plan_return_is_minus_route_hours_minus_the_penalty_per_unassigned_job(cpu_config):
    vehicles = make_vehicles(2)
    jobs     = make_jobs(4)
    plan     = RoutingState(routes=[make_route(vehicles[0], jobs[:2], cost=5400), make_route(vehicles[1], jobs[2:3], cost=1800)], unassigned_ids={3})

    assert RewardCalculator(cpu_config.reward).plan_return(plan) == pytest.approx(-2.0 - cpu_config.reward.unassigned_penalty)
