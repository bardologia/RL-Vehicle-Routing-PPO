import math

import pytest
import torch

from core.training      import PPO, RolloutCollector, RolloutMemory
from model.policy_model import Policy


STAT_KEYS = {"policy_loss", "value_loss", "entropy", "kl", "clip_fraction", "grad_norm", "explained_variance", "epochs", "learning_rate", "entropy_coefficient"}


def collected_memory(cpu_config, policy, episodes=3):
    collector = RolloutCollector(cpu_config, policy)
    memory    = RolloutMemory()

    for episode in collector.collect(list(range(episodes))):
        last = len(episode.actions) - 1
        for step, graph in enumerate(episode.graphs):
            memory.add(graph, episode.actions[step], episode.log_probs[step], episode.values[step], episode.rewards[step], step == last)

    collector.close()
    return memory


@pytest.fixture
def setup(cpu_config, seeded, fake_vroom):
    cpu_config.training.minibatch_size     = 8
    cpu_config.training.num_epochs         = 2
    cpu_config.ppo.kl_divergence_threshold = 100.0

    policy = Policy(cpu_config.model).eval()
    return PPO(policy, cpu_config), collected_memory(cpu_config, policy)


def test_optimizer_groups_cover_every_policy_parameter_once(setup):
    ppo, _ = setup

    covered = [id(parameter) for group in ppo.optimizer.param_groups for parameter in group["params"]]

    assert sorted(covered) == sorted(id(parameter) for parameter in ppo.policy.parameters())
    assert [group["name"] for group in ppo.optimizer.param_groups] == ["vehicle_actor", "critic", "graph_embedding"]


def test_update_changes_every_module_and_stays_finite(setup):
    ppo, memory = setup
    before      = {name: value.clone() for name, value in ppo.policy.state_dict().items()}

    ppo.update(memory, 0)

    after = ppo.policy.state_dict()
    for prefix in ("vehicle_actor", "critic", "graph_embedding"):
        assert any(not torch.equal(before[name], after[name]) for name in after if name.startswith(prefix))
    assert all(torch.isfinite(value).all() for value in after.values())


def test_update_reports_finite_statistics_and_leaves_the_memory_alone(setup):
    ppo, memory = setup
    size        = len(memory)

    stats = ppo.update(memory, 0)

    assert set(stats) == STAT_KEYS
    assert all(math.isfinite(value) for value in stats.values())
    assert stats["epochs"] == 2
    assert 0.0 <= stats["entropy"] <= 1.0 + 1e-6
    assert stats["explained_variance"] <= 1.0
    assert len(memory) == size
    assert not ppo.policy.training


def test_update_follows_the_schedules_of_its_index(setup, cpu_config):
    ppo, memory = setup

    first = ppo.update(memory, 0)
    last  = ppo.update(memory, cpu_config.training.num_updates - 1)

    assert first["learning_rate"] == pytest.approx(0.1 * cpu_config.lr.lr_vehicle_actor)
    assert last["learning_rate"] == pytest.approx(cpu_config.lr.lr_min)
    assert first["entropy_coefficient"] == pytest.approx(cpu_config.entropy.entropy_start)
    assert last["entropy_coefficient"] == pytest.approx(cpu_config.entropy.entropy_end)


def test_kl_early_stop_ends_the_update_after_the_first_epoch(setup, cpu_config):
    ppo, memory                            = setup
    cpu_config.training.num_epochs         = 5
    cpu_config.ppo.kl_divergence_threshold = -1.0
    ppo.early_stopping.threshold           = -1.0

    assert ppo.update(memory, 0)["epochs"] == 1


def test_first_epoch_starts_on_the_rollout_policy(setup):
    ppo, memory = setup
    data        = ppo._prepare(memory)

    _, stats = ppo._losses(memory, data, list(range(len(memory))))

    assert stats["kl"] == pytest.approx(0.0, abs=1e-6)
    assert stats["clip_fraction"] == 0.0
