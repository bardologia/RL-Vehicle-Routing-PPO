from core.shared     import ScenarioSampler
from tools.auxiliary import haversine_distance


def test_same_seed_draws_the_same_scenario_and_other_seeds_differ(cpu_config):
    sampler = ScenarioSampler(cpu_config.env)

    assert sampler.sample(5) == sampler.sample(5)
    assert sampler.sample(5) != sampler.sample(6)


def test_counts_capacities_and_service_times_stay_inside_their_bounds(cpu_config):
    env       = cpu_config.env
    scenarios = [ScenarioSampler(env).sample(seed) for seed in range(200)]

    assert {len(scenario.vehicles) for scenario in scenarios} == set(range(env.vehicles_min, env.vehicles_max + 1))
    assert {len(scenario.jobs) for scenario in scenarios} == set(range(env.jobs_min, env.jobs_max + 1))
    assert {vehicle.capacity for scenario in scenarios for vehicle in scenario.vehicles} == set(range(env.capacity_min, env.capacity_max + 1))
    assert all(env.service_min <= job.service <= env.service_max for scenario in scenarios for job in scenario.jobs)
    assert all(scenario.shift_seconds == env.shift_seconds and scenario.depot_service == env.depot_service for scenario in scenarios)


def test_locations_fill_the_service_disc_and_the_depot_stays_near_the_centre(cpu_config):
    env       = cpu_config.env
    sampler   = ScenarioSampler(env)
    scenarios = [sampler.sample(seed) for seed in range(300)]
    points    = [job.location for scenario in scenarios for job in scenario.jobs] + [vehicle.start for scenario in scenarios for vehicle in scenario.vehicles]
    reach     = [haversine_distance(env.center[0], env.center[1], lon, lat)[0] / 1000.0 for lon, lat in points]
    depots    = [haversine_distance(env.center[0], env.center[1], scenario.depot[0], scenario.depot[1])[0] / 1000.0 for scenario in scenarios]

    assert max(reach) <= 1.01 * env.radius
    assert max(reach) > 0.95 * env.radius
    assert max(depots) <= 1.01 * env.depot_radius
