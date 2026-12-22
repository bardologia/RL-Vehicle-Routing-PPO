"""PPO for the single vehicle categorical of the assignment-v1 task: rollout memory, generalised advantage estimation and the clipped update."""

from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

import numpy as np
import torch
import torch.nn    as nn
import torch.optim as optim
from torch_geometric.data import Batch, HeteroData

from configuration      import Config
from model.policy_model import Policy
from .schedulers        import EntropyScheduler, EpochEarlyStopping, LRScheduler


@dataclass(frozen=True)
class AdvantageSpec:
    """Numerical threshold of generalised advantage estimation.

    Attributes:
        terminal_threshold : Cutoff above which a float done flag marks an episode boundary.
    """

    terminal_threshold : float = 0.5


@dataclass(frozen=True)
class PPONumericsSpec:
    """Numerical stability and loss constants of the clipped PPO update.

    Attributes:
        adam_eps         : Adam epsilon preventing division by near-zero second moments.
        advantage_eps    : Epsilon added to advantage standard deviation during normalisation.
        variance_eps     : Minimum return variance below which explained variance is reported as zero.
        min_options      : Floor on finite action count before taking log for entropy normalisation.
        value_loss_scale : Factor applied to mean squared value error.
        mean_stat_keys   : Diagnostic keys averaged across all minibatch steps of an update.
    """

    adam_eps         : float           = 1e-5
    advantage_eps    : float           = 1e-8
    variance_eps     : float           = 1e-12
    min_options      : int             = 2
    value_loss_scale : float           = 0.5
    mean_stat_keys   : tuple[str, ...] = ("policy_loss", "value_loss", "entropy", "clip_fraction", "grad_norm")


class RolloutMemory:
    """Decisions of the episodes collected for one update, in episode order, each episode closed by a done flag.

    Attributes:
        graphs    : Observation graph of every decision, on the CPU.
        actions   : Chosen vehicle index of every decision.
        log_probs : Log-probability of the chosen vehicle under the rollout policy, in nats.
        values    : Critic estimate at every decision, in reward units.
        rewards   : Step reward of every decision.
        dones     : Whether the decision was the last of its episode.
    """

    def __init__(self) -> None:
        """Start empty."""
        self.graphs    : list[HeteroData] = []
        self.actions   : list[int]        = []
        self.log_probs : list[float]      = []
        self.values    : list[float]      = []
        self.rewards   : list[float]      = []
        self.dones     : list[bool]       = []

    def __len__(self) -> int:
        """Return the number of stored decisions."""
        return len(self.actions)

    def add(self, graph: HeteroData, action: int, log_prob: float, value: float, reward: float, done: bool) -> None:
        """Append one decision."""
        self.graphs.append(graph)
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

    def clear(self) -> None:
        """Drop every stored decision."""
        self.__init__()


class AdvantageEstimator:
    """Generalised advantage estimation over a buffer of whole episodes; a done step has no successor, so nothing flows across episodes.

    Attributes:
        gamma      : Discount factor.
        gae_lambda : GAE trade-off between TD errors and Monte Carlo returns.
        spec       : AdvantageSpec holding the terminal-flag threshold.
    """

    def __init__(self, gamma: float, gae_lambda: float, spec: AdvantageSpec = AdvantageSpec()) -> None:
        """Keep the discount and the GAE lambda."""
        self.gamma      = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.spec       = spec

    def estimate(self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the advantages and the value targets of every step.

        Args:
            rewards : Step rewards, shape (T,).
            values  : Critic estimates at every step, shape (T,).
            dones   : 1.0 where the step ends its episode, shape (T,).

        Returns:
            The advantages of shape (T,) and the returns (advantages + values) of shape (T,).
        """
        reward_list = rewards.tolist()
        value_list  = values.tolist()
        done_list   = dones.tolist()
        advantages  = [0.0] * len(reward_list)
        following   = 0.0

        for t in reversed(range(len(reward_list))):
            terminal      = done_list[t] > self.spec.terminal_threshold
            next_value    = 0.0 if terminal else value_list[t + 1]
            next_gae      = 0.0 if terminal else following
            delta         = reward_list[t] + self.gamma * next_value - value_list[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * next_gae
            following     = advantages[t]

        advantage_tensor = torch.tensor(advantages, dtype=values.dtype, device=values.device)
        return advantage_tensor, advantage_tensor + values


class PPO:
    """Clipped PPO update of the policy's vehicle categorical and critic, with per-module learning rates and update-indexed schedules.

    Attributes:
        policy            : Policy being optimised.
        config            : Config whose ppo, lr, entropy and training sections drive the update.
        numerics          : PPONumericsSpec holding stability epsilons and loss scaling constants.
        optimizer         : Adam over three groups: vehicle_actor, critic and graph_embedding.
        lr_scheduler      : LRScheduler over the run's updates.
        entropy_scheduler : EntropyScheduler over the run's updates.
        early_stopping    : EpochEarlyStopping on the epoch's mean approximate KL.
        advantage         : AdvantageEstimator producing advantages and returns.
        entropy_coef      : Entropy coefficient of the running update.
    """

    def __init__(self, policy: Policy, config: Config, numerics: PPONumericsSpec = PPONumericsSpec()) -> None:
        """Build the optimizer, the schedules and the advantage estimator for `config.training.num_updates` updates."""
        self.policy   = policy
        self.config   = config
        self.numerics = numerics

        rates        = config.lr
        num_updates  = config.training.num_updates
        param_groups = [
            {"params": list(policy.vehicle_actor.parameters()),   "lr": rates.lr_vehicle_actor, "name": "vehicle_actor"},
            {"params": list(policy.critic.parameters()),          "lr": rates.lr_critic,        "name": "critic"},
            {"params": list(policy.graph_embedding.parameters()), "lr": rates.lr_embedding,     "name": "graph_embedding"},
        ]

        self.optimizer         = optim.Adam(param_groups, eps=numerics.adam_eps)
        self.lr_scheduler      = LRScheduler(self.optimizer, warmup_steps=round(num_updates * rates.lr_warmup_fraction), total_steps=num_updates, lr_min=rates.lr_min)
        self.entropy_scheduler = EntropyScheduler(config.entropy.entropy_start, config.entropy.entropy_end, anneal_steps=round(num_updates * config.entropy.entropy_anneal_fraction))
        self.early_stopping    = EpochEarlyStopping(config.ppo.kl_divergence_threshold)
        self.advantage         = AdvantageEstimator(config.ppo.gamma, config.ppo.gae_lambda)
        self.entropy_coef      = config.entropy.entropy_start

    def _schedule(self, update_index: int) -> float:
        """Set the learning rates and the entropy coefficient of update `update_index`; return the vehicle actor's learning rate."""
        self.entropy_coef = self.entropy_scheduler.coef(update_index)
        return self.lr_scheduler.apply(update_index)

    def _prepare(self, memory: RolloutMemory) -> dict[str, torch.Tensor]:
        """Return the memory as tensors on the policy device, with advantages, normalised advantages and returns."""
        device  = self.policy.device
        rewards = torch.tensor(memory.rewards, dtype=torch.float32, device=device)
        values  = torch.tensor(memory.values, dtype=torch.float32, device=device)
        dones   = torch.tensor(memory.dones, dtype=torch.float32, device=device)

        advantages, returns = self.advantage.estimate(rewards, values, dones)
        normalized          = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + self.numerics.advantage_eps)

        return {
            "actions"    : torch.tensor(memory.actions, dtype=torch.long, device=device),
            "log_probs"  : torch.tensor(memory.log_probs, dtype=torch.float32, device=device),
            "values"     : values,
            "returns"    : returns,
            "advantages" : normalized,
        }

    def _losses(self, memory: RolloutMemory, data: Mapping[str, torch.Tensor], indices: Sequence[int] | np.ndarray) -> tuple[torch.Tensor, dict[str, float]]:
        """Return the total loss of one minibatch and its diagnostics.

        Args:
            memory  : Memory holding the observation graphs.
            data    : Tensors from `_prepare`.
            indices : Positions of the minibatch's decisions in the memory, shape (K,).

        Returns:
            The scalar loss (clipped policy loss + value_loss_coef * value loss - entropy_coef * normalised entropy) and a dict of floats: policy_loss, value_loss, entropy, kl, clip_fraction.
        """
        positions      = torch.as_tensor(indices, dtype=torch.long, device=self.policy.device)
        logits, values = self.policy(Batch.from_data_list([memory.graphs[index] for index in indices]))

        distribution = torch.distributions.Categorical(logits=logits.float())
        log_probs    = distribution.log_prob(data["actions"][positions])
        options      = torch.isfinite(logits).sum(dim=-1).clamp(min=self.numerics.min_options).float()
        entropy      = (distribution.entropy() / torch.log(options)).mean()

        clip       = self.config.ppo.clip_ratio
        advantages = data["advantages"][positions]
        log_ratio  = log_probs - data["log_probs"][positions]
        ratio      = torch.exp(log_ratio)

        policy_loss = -torch.min(ratio * advantages, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages).mean()
        value_loss  = self.numerics.value_loss_scale * (data["returns"][positions] - values.float()).pow(2).mean()
        loss        = policy_loss + self.config.ppo.value_loss_coef * value_loss - self.entropy_coef * entropy

        with torch.no_grad():
            kl            = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()

        stats = {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "entropy": entropy.item(), "kl": kl.item(), "clip_fraction": clip_fraction.item()}
        return loss, stats

    def _step(self, loss: torch.Tensor) -> float:
        """Back-propagate the loss, clip the global gradient norm and step the optimizer; return the norm before clipping."""
        self.optimizer.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=self.config.ppo.gradient_clip_max_norm)
        self.optimizer.step()
        return float(norm)

    def _epoch(self, memory: RolloutMemory, data: Mapping[str, torch.Tensor]) -> list[dict[str, float]]:
        """Run one shuffled pass of minibatch steps over the memory and return the diagnostics of every step."""
        size    = self.config.training.minibatch_size
        order   = np.random.permutation(len(memory))
        records = []

        for start in range(0, len(order), size):
            loss, stats        = self._losses(memory, data, order[start:start + size])
            stats["grad_norm"] = self._step(loss)
            records.append(stats)

        return records

    def _explained_variance(self, data: Mapping[str, torch.Tensor]) -> float:
        """Return 1 - Var(returns - values) / Var(returns) of the rollout critic, 0 when the returns do not vary."""
        returns  = data["returns"]
        variance = float(returns.var(unbiased=False))
        if variance < self.numerics.variance_eps:
            return 0.0
        return 1.0 - float((returns - data["values"]).var(unbiased=False)) / variance

    def update(self, memory: RolloutMemory, update_index: int) -> dict[str, float]:
        """Optimise the policy on the memory for up to `training.num_epochs` epochs.

        Args:
            memory       : Decisions of the update's episodes; left untouched.
            update_index : Index of the update in the run, which sets the learning rates and the entropy coefficient.

        Returns:
            Means over every minibatch step of policy_loss, value_loss, entropy (normalised by log of the fleet size), clip_fraction and grad_norm; kl as the mean approximate KL of the last epoch run; explained_variance of the rollout critic; epochs run; learning_rate of the vehicle actor; entropy_coefficient.
        """
        self.policy.train()
        learning_rate = self._schedule(update_index)
        data          = self._prepare(memory)
        records       = []
        epochs        = 0

        for _ in range(self.config.training.num_epochs):
            epoch     = self._epoch(memory, data)
            epoch_kl  = float(np.mean([record["kl"] for record in epoch]))
            records  += epoch
            epochs   += 1

            if self.early_stopping.should_stop(epoch_kl):
                break

        self.policy.eval()

        stats = {key: float(np.mean([record[key] for record in records])) for key in self.numerics.mean_stat_keys}
        stats["kl"]                  = epoch_kl
        stats["explained_variance"]  = self._explained_variance(data)
        stats["epochs"]              = epochs
        stats["learning_rate"]       = learning_rate
        stats["entropy_coefficient"] = self.entropy_coef
        return stats
