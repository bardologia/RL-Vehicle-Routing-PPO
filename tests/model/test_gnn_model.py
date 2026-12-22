import torch
from torch_geometric.data import Batch

from core.shared     import GraphBuilder, GraphSpec, RoutingState, Vehicle
from model.gnn_model import GNN
from tests.conftest  import make_route, make_scenario


def build_graph(cpu_config, num_jobs, num_vehicles, cursor=0, plan=None):
    scenario = make_scenario(num_jobs=num_jobs, num_vehicles=num_vehicles)
    return GraphBuilder(cpu_config.env).build(scenario, plan or RoutingState(), cursor)


def test_encoders_read_the_graph_builder_dimensions(cpu_config):
    spec = GraphSpec()
    gnn  = GNN(cpu_config.model)

    assert gnn.encoders["job"].in_features == spec.job_dim
    assert gnn.encoders["vehicle"].in_features == spec.vehicle_dim
    assert gnn.context_encoder.in_features == spec.context_dim


def test_every_layer_convolves_every_relation(cpu_config):
    spec = GraphSpec()
    gnn  = GNN(cpu_config.model)

    assert len(gnn.convs) == cpu_config.model.gnn_num_layers
    assert all(set(conv.convs.keys()) == set(spec.relations) for conv in gnn.convs)


def test_forward_emits_node_embeddings_and_one_context_per_graph(cpu_config, seeded):
    gnn    = GNN(cpu_config.model)
    graphs = [build_graph(cpu_config, 5, 3), build_graph(cpu_config, 8, 2)]

    embeddings, context = gnn(Batch.from_data_list(graphs))

    assert embeddings["job"].shape == (13, cpu_config.model.policy_embedding_dim)
    assert embeddings["vehicle"].shape == (5, cpu_config.model.policy_embedding_dim)
    assert context.shape == (2, gnn.context_dim)
    assert gnn.context_dim == 2 * cpu_config.model.policy_embedding_dim + cpu_config.model.context_embedding_dim
    assert torch.isfinite(context).all()


def test_batched_context_matches_the_single_graph_context(cpu_config, seeded):
    gnn    = GNN(cpu_config.model)
    graphs = [build_graph(cpu_config, 5, 3), build_graph(cpu_config, 8, 2, cursor=4)]

    _, batched = gnn(Batch.from_data_list(graphs))

    for row, graph in enumerate(graphs):
        _, single = gnn(Batch.from_data_list([graph]))
        assert torch.allclose(batched[row], single[0], atol=1e-5)


def test_vehicle_embedding_sees_the_route_of_its_vehicle(cpu_config, seeded):
    scenario = make_scenario(num_jobs=4, num_vehicles=2)
    plan     = RoutingState(routes=[make_route(scenario.vehicles[0], scenario.jobs[:2])])
    builder  = GraphBuilder(cpu_config.env)
    gnn      = GNN(cpu_config.model)

    empty, _  = gnn(Batch.from_data_list([builder.build(scenario, RoutingState(), 2)]))
    routed, _ = gnn(Batch.from_data_list([builder.build(scenario, plan, 2)]))

    assert (empty["vehicle"][0] - routed["vehicle"][0]).abs().max() > 1e-4


def test_vehicle_embedding_responds_to_capacity(cpu_config, seeded):
    scenario          = make_scenario(num_jobs=3, num_vehicles=2)
    scenario.vehicles = [Vehicle(id=0, start=scenario.vehicles[0].start, capacity=3), Vehicle(id=1, start=scenario.vehicles[0].start, capacity=5)]

    embeddings, _ = GNN(cpu_config.model)(Batch.from_data_list([GraphBuilder(cpu_config.env).build(scenario, RoutingState(), 0)]))

    assert (embeddings["vehicle"][0] - embeddings["vehicle"][1]).abs().max() > 1e-4
