import math

import pytest
import torch
from torch_geometric.data import Batch # type: ignore

from configuration.model import ModelConfig
from core.shared import AssignmentEnvironment, GraphBuilder, RoutingState
from model.policy_model import Decision, Policy, PolicyCheckpoint
from tests.conftest import make_scenario


def build_graph(cpu_config, num_jobs, num_vehicles, cursor=0):
    return GraphBuilder(cpu_config.env).build(make_scenario(num_jobs=num_jobs, num_vehicles=num_vehicles), RoutingState(), cursor)


@pytest.fixture
def policy(cpu_config, seeded):
    return Policy(cpu_config.model).eval()


def test_forward_pads_the_logits_to_the_largest_fleet(policy, cpu_config):
    graphs         = [build_graph(cpu_config, 5, 3), build_graph(cpu_config, 4, 2), build_graph(cpu_config, 6, 4, cursor=3)]
    logits, values = policy(Batch.from_data_list(graphs))

    assert logits.shape == (3, 4)
    assert values.shape == (3,)
    assert torch.isfinite(logits[0, :3]).all() and torch.isinf(logits[0, 3])
    assert torch.isfinite(logits[1, :2]).all() and torch.isinf(logits[1, 2:]).all()
    assert torch.isfinite(logits[2]).all()


def test_batched_forward_matches_the_single_graph_forward(policy, cpu_config):
    graphs                     = [build_graph(cpu_config, 5, 3), build_graph(cpu_config, 7, 2, cursor=6)]
    batch_logits, batch_values = policy(Batch.from_data_list(graphs))

    for row, graph in enumerate(graphs):
        logits, value = policy(Batch.from_data_list([graph]))
        fleet         = graph["vehicle"].num_nodes
        assert torch.allclose(batch_logits[row, :fleet], logits[0, :fleet], atol=1e-5)
        assert torch.allclose(batch_values[row], value[0], atol=1e-5)


def test_the_logits_depend_on_which_job_is_current(policy, cpu_config):
    first, _  = policy(Batch.from_data_list([build_graph(cpu_config, 5, 3, cursor=0)]))
    second, _ = policy(Batch.from_data_list([build_graph(cpu_config, 5, 3, cursor=4)]))

    assert not torch.allclose(first, second)


def test_act_returns_a_normalised_decision_over_the_fleet(policy, cpu_config):
    decision = policy.act(build_graph(cpu_config, 5, 3))

    assert isinstance(decision, Decision)
    assert 0 <= decision.vehicle < 3
    assert len(decision.probabilities) == 3
    assert sum(decision.probabilities) == pytest.approx(1.0, abs=1e-5)
    assert decision.log_prob == pytest.approx(math.log(decision.probabilities[decision.vehicle]), abs=1e-5)


def test_greedy_act_takes_the_most_probable_vehicle(policy, cpu_config):
    decision = policy.act(build_graph(cpu_config, 5, 4), greedy=True)

    assert decision.vehicle == max(range(4), key=lambda index: decision.probabilities[index])


def test_seeded_generators_reproduce_the_samples(policy, cpu_config):
    graph = build_graph(cpu_config, 5, 4)

    generator = torch.Generator().manual_seed(7)
    first     = [policy.act(graph, generator=generator).vehicle for _ in range(20)]
    generator = torch.Generator().manual_seed(7)
    second    = [policy.act(graph, generator=generator).vehicle for _ in range(20)]

    assert first == second
    assert len(set(first)) > 1


def test_act_batch_matches_act_graph_by_graph(policy, cpu_config):
    graphs    = [build_graph(cpu_config, 5, 3), build_graph(cpu_config, 4, 2, cursor=1)]
    batched   = policy.act_batch(graphs, generators=[torch.Generator().manual_seed(seed) for seed in (1, 2)])
    separated = [policy.act(graph, generator=torch.Generator().manual_seed(seed)) for graph, seed in zip(graphs, (1, 2))]

    for together, alone in zip(batched, separated):
        assert together.vehicle == alone.vehicle
        assert together.probabilities == pytest.approx(alone.probabilities, abs=1e-5)
        assert together.value == pytest.approx(alone.value, abs=1e-5)


def test_gradients_reach_the_encoder_from_actor_and_critic(policy, cpu_config):
    logits, values = policy(Batch.from_data_list([build_graph(cpu_config, 5, 3)]))

    (torch.log_softmax(logits, dim=-1)[0, 1] + values.sum()).backward()

    assert policy.graph_embedding.encoders["job"].weight.grad.abs().sum() > 0
    assert policy.vehicle_actor[0].weight.grad.abs().sum() > 0
    assert policy.critic[0].weight.grad.abs().sum() > 0


def test_checkpoint_carries_the_task_marker_and_restores_the_policy(policy, cpu_config, tmp_path):
    cpu_config.model.policy_actor_hidden_1 = 96
    widened                                = Policy(cpu_config.model)
    path                                   = PolicyCheckpoint().save(widened, cpu_config.model, "policy.pt", str(tmp_path), training_state={"update_index": 3})

    stored = torch.load(path, weights_only=False)
    assert stored["training_state"]["task"] == AssignmentEnvironment.TASK == "assignment-v1"
    assert stored["training_state"]["update_index"] == 3
    assert "optimizer_state_dict" not in stored

    restored, checkpoint = PolicyCheckpoint().restore("policy.pt", str(tmp_path), map_location="cpu")
    assert restored.vehicle_actor[0].out_features == 96
    assert not restored.training
    assert all(torch.equal(a, b) for a, b in zip(restored.state_dict().values(), widened.state_dict().values()))
    assert checkpoint["training_state"]["model"]["policy_actor_hidden_1"] == 96


def test_load_fills_an_existing_policy(policy, cpu_config, tmp_path):
    PolicyCheckpoint().save(policy, cpu_config.model, "policy.pt", str(tmp_path))
    target = Policy(ModelConfig())

    PolicyCheckpoint().load(target, "policy.pt", str(tmp_path), map_location="cpu")

    assert all(torch.equal(a, b) for a, b in zip(target.state_dict().values(), policy.state_dict().values()))


@pytest.mark.parametrize("training_state", [None, {}, {"task": "dynamic-routing"}])
def test_checkpoints_without_the_task_marker_are_refused(policy, tmp_path, training_state):
    torch.save({"model_state_dict": policy.state_dict(), "training_state": training_state}, tmp_path / "old.pt")

    with pytest.raises(ValueError, match="not an assignment-v1 checkpoint"):
        PolicyCheckpoint().read("old.pt", str(tmp_path), map_location="cpu")
