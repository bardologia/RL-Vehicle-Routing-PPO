from core.shared    import GraphBuilder, RoutingState
from core.training  import RolloutMemory
from tests.conftest import make_scenario


def test_memory_appends_aligned_decisions_and_clears(cpu_config):
    graph  = GraphBuilder(cpu_config.env).build(make_scenario(num_jobs=3, num_vehicles=2), RoutingState(), 0)
    memory = RolloutMemory()

    memory.add(graph, 1, -0.69, -2.5, -0.25, False)
    memory.add(graph, 0, -0.71, -2.25, -2.0, True)

    assert len(memory) == 2
    assert memory.actions == [1, 0]
    assert memory.log_probs == [-0.69, -0.71]
    assert memory.values == [-2.5, -2.25]
    assert memory.rewards == [-0.25, -2.0]
    assert memory.dones == [False, True]
    assert memory.graphs[0] is graph

    memory.clear()

    assert len(memory) == 0
    assert memory.graphs == [] and memory.rewards == [] and memory.dones == []
