import pytest
import torch
from torch_geometric.data import Batch # type: ignore

from core.shared import GraphBuilder, RoutingState
from tests.conftest import FAKE_DEPOT, make_route, make_scenario


def assigned_plan(scenario):
    vehicles = scenario.vehicles
    jobs     = scenario.jobs
    return RoutingState(routes=[make_route(vehicles[0], [jobs[0], jobs[2]], cost=1800)], unassigned_ids={1})


def test_shapes_follow_the_feature_names(cpu_config):
    scenario = make_scenario(num_jobs=5, num_vehicles=3)
    data     = GraphBuilder(cpu_config.env).build(scenario, RoutingState(), 0)

    assert data["job"].x.shape == (5, GraphBuilder.JOB_DIM) == (5, len(GraphBuilder.JOB_FEATURES))
    assert data["vehicle"].x.shape == (3, GraphBuilder.VEHICLE_DIM) == (3, len(GraphBuilder.VEHICLE_FEATURES))
    assert data.context.shape == (1, GraphBuilder.CONTEXT_DIM)
    assert set(data.edge_types) == set(GraphBuilder.RELATIONS)
    assert all(data[relation].edge_attr.shape[1] == GraphBuilder.EDGE_DIM for relation in GraphBuilder.RELATIONS)


def test_relations_connect_every_job_pair_and_every_job_vehicle_pair(cpu_config):
    data = GraphBuilder(cpu_config.env).build(make_scenario(num_jobs=5, num_vehicles=3), RoutingState(), 0)

    assert data[("job", "link", "job")].edge_index.shape == (2, 5 * 4)
    assert data[("job", "link", "vehicle")].edge_index.shape == (2, 5 * 3)
    assert data[("vehicle", "link", "job")].edge_index.shape == (2, 5 * 3)
    assert not bool((data[("job", "link", "job")].edge_index[0] == data[("job", "link", "job")].edge_index[1]).any())


def test_a_single_job_has_no_job_job_edges(cpu_config):
    data = GraphBuilder(cpu_config.env).build(make_scenario(num_jobs=1, num_vehicles=2), RoutingState(), 0)

    assert data[("job", "link", "job")].edge_index.shape == (2, 0)
    assert data[("job", "link", "job")].edge_attr.shape == (0, GraphBuilder.EDGE_DIM)


def test_status_one_hot_and_current_mask_follow_the_cursor_and_the_plan(cpu_config):
    scenario = make_scenario(num_jobs=5, num_vehicles=2)
    builder  = GraphBuilder(cpu_config.env)
    data     = builder.build(scenario, assigned_plan(scenario), 3)
    columns  = [GraphBuilder.JOB_FEATURES.index(status) for status in GraphBuilder.STATUSES]
    onehot   = data["job"].x[:, columns]

    assert builder.statuses(scenario, assigned_plan(scenario), 3) == ["assigned", "unassigned", "assigned", "current", "pending"]
    assert onehot.tolist() == [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]
    assert data["job"].current.tolist() == [False, False, False, True, False]


def test_positions_are_relative_to_the_depot_and_scaled_by_the_radius(cpu_config):
    scenario = make_scenario(num_jobs=2, num_vehicles=1)
    scenario.jobs[0].location = FAKE_DEPOT

    data = GraphBuilder(cpu_config.env).build(scenario, RoutingState(), 0)

    assert data["job"].x[0, :2].tolist() == [0.0, 0.0]
    assert data["job"].x[1, 0].item() > 0.0
    assert data["job"].x[1, 2].item() == pytest.approx(scenario.jobs[1].service / 3600.0)


def test_vehicle_features_describe_capacity_load_and_shift_use(cpu_config):
    scenario = make_scenario(num_jobs=4, num_vehicles=2, capacity=4, shift_seconds=10_000)
    plan     = assigned_plan(scenario)
    route    = plan.route_of_vehicle(0)
    env      = cpu_config.env
    features = GraphBuilder(cpu_config.env).build(scenario, plan, 3)["vehicle"].x
    column   = {name: GraphBuilder.VEHICLE_FEATURES.index(name) for name in GraphBuilder.VEHICLE_FEATURES}

    assert features[0, column["capacity"]].item() == pytest.approx(4 / env.capacity_max)
    assert features[0, column["assigned"]].item() == pytest.approx(2 / env.jobs_max)
    assert features[0, column["duration"]].item() == pytest.approx(route.duration / 10_000)
    assert features[0, column["free"]].item() == pytest.approx((10_000 - route.finish) / 10_000)
    assert features[1, [column["assigned"], column["duration"], column["free"]]].tolist() == [0.0, 0.0, 1.0]


def test_links_mark_the_serving_vehicle_and_jobs_sharing_a_route(cpu_config):
    scenario = make_scenario(num_jobs=4, num_vehicles=2)
    data     = GraphBuilder(cpu_config.env).build(scenario, assigned_plan(scenario), 3)
    linked   = GraphBuilder.EDGE_FEATURES.index("linked")

    job_vehicle = data[("job", "link", "vehicle")]
    served      = {tuple(pair) for pair, attr in zip(job_vehicle.edge_index.T.tolist(), job_vehicle.edge_attr.tolist()) if attr[linked] == 1.0}
    assert served == {(0, 0), (2, 0)}

    job_job = data[("job", "link", "job")]
    shared  = {tuple(pair) for pair, attr in zip(job_job.edge_index.T.tolist(), job_job.edge_attr.tolist()) if attr[linked] == 1.0}
    assert shared == {(0, 2), (2, 0)}

    vehicle_job = data[("vehicle", "link", "job")]
    reverse     = {tuple(pair) for pair, attr in zip(vehicle_job.edge_index.T.tolist(), vehicle_job.edge_attr.tolist()) if attr[linked] == 1.0}
    assert reverse == {(0, 0), (0, 2)}


def test_job_vehicle_distance_measures_the_nearest_point_the_vehicle_visits(cpu_config):
    scenario = make_scenario(num_jobs=4, num_vehicles=2)
    builder  = GraphBuilder(cpu_config.env)
    distance = GraphBuilder.EDGE_FEATURES.index("distance")

    empty  = builder.build(scenario, RoutingState(), 3)[("job", "link", "vehicle")]
    routed = builder.build(scenario, assigned_plan(scenario), 3)[("job", "link", "vehicle")]

    def gap(edges, job_id, vehicle_id):
        pairs = edges.edge_index.T.tolist()
        return edges.edge_attr[pairs.index([job_id, vehicle_id]), distance].item()

    assert gap(routed, 2, 0) == 0.0
    assert gap(routed, 3, 0) < gap(empty, 3, 0)
    assert gap(routed, 3, 1) == gap(empty, 3, 1)


def test_context_counts_jobs_still_to_assign_and_the_fleet(cpu_config):
    env      = cpu_config.env
    scenario = make_scenario(num_jobs=5, num_vehicles=2)
    context  = GraphBuilder(env).build(scenario, assigned_plan(scenario), 3).context

    assert context.tolist() == [[pytest.approx(2 / env.jobs_max), pytest.approx(2 / env.vehicles_max)]]


def test_batched_graphs_keep_one_current_job_per_graph(cpu_config):
    builder = GraphBuilder(cpu_config.env)
    first   = builder.build(make_scenario(num_jobs=3, num_vehicles=2), RoutingState(), 1)
    second  = builder.build(make_scenario(num_jobs=6, num_vehicles=4), RoutingState(), 4)
    batch   = Batch.from_data_list([first, second])

    assert batch["job"].current.nonzero().flatten().tolist() == [1, 3 + 4]
    assert batch.context.shape == (2, GraphBuilder.CONTEXT_DIM)
    assert batch["vehicle"].x.shape[0] == 6
    assert torch.equal(batch["vehicle"].batch, torch.tensor([0, 0, 1, 1, 1, 1]))
