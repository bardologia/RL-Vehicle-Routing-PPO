"""Single-head policy of the assignment-v1 task: a categorical over the fleet for the current job, a critic, and the checkpoint format that carries the task marker."""

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses     import asdict, dataclass

import torch
import torch.nn as nn
from torch_geometric.data  import Batch, HeteroData
from torch_geometric.utils import to_dense_batch

from configuration.model import ModelConfig
from core.shared         import GraphSpec, TaskSpec
from .gnn_model          import GNN


@dataclass(frozen=True)
class PolicyInitSpec:
    """Orthogonal initialisation gains, bias constant and logit padding value of the policy network.

    Attributes:
        hidden_gain      : Orthogonal weight gain for hidden actor and critic layers.
        actor_head_gain  : Orthogonal weight gain for the final actor scoring layer.
        critic_head_gain : Orthogonal weight gain for the final critic value layer.
        bias_const       : Constant initial bias for all linear actor and critic layers.
        pad_fill         : Logit fill value for padded vehicle slots in ragged batches.
    """

    hidden_gain      : float = math.sqrt(2.0)
    actor_head_gain  : float = 0.01
    critic_head_gain : float = 1.0
    bias_const       : float = 0.0
    pad_fill         : float = float("-inf")


@dataclass(frozen=True)
class CheckpointKeys:
    """Dictionary keys of the policy checkpoint payload.

    Attributes:
        model_state_dict     : Top-level key for the policy state dict.
        training_state       : Top-level key for the training metadata dict.
        optimizer_state_dict : Top-level key for the optional optimizer state dict.
        task                 : Key inside `training_state` holding the task identifier.
        model                : Key inside `training_state` holding the serialised ModelConfig.
    """

    model_state_dict     : str = "model_state_dict"
    training_state       : str = "training_state"
    optimizer_state_dict : str = "optimizer_state_dict"
    task                 : str = "task"
    model                : str = "model"


@dataclass
class Decision:
    """One vehicle pick of the policy for the current job.

    Attributes:
        vehicle       : Index of the chosen vehicle in the scenario's fleet.
        log_prob      : Log-probability of the chosen vehicle, in nats.
        value         : Critic estimate of the return still to come, in reward units.
        probabilities : Probability of every vehicle, in fleet order.
    """

    vehicle       : int
    log_prob      : float
    value         : float
    probabilities : list[float]


class Policy(nn.Module):
    """Scores every vehicle for the current job and estimates the return still to come.

    The logit of vehicle i is MLP([vehicle embedding i, current-job embedding, graph context]); the critic is MLP(graph context). Graphs of a batch may hold different fleet sizes, so the logits come back padded with -inf to the largest fleet of the batch.

    Attributes:
        init_spec       : PolicyInitSpec holding initialisation gains and padding value.
        graph_spec      : GraphSpec defining node type names.
        graph_embedding : GNN encoding the observation graphs.
        vehicle_actor   : MLP scoring one vehicle for the current job.
        critic          : MLP estimating the return from the graph context.
    """

    def __init__(self, model_config: ModelConfig, init_spec: PolicyInitSpec = PolicyInitSpec(), graph_spec: GraphSpec = GraphSpec()) -> None:
        """Build the encoder, the vehicle actor and the critic from the model widths."""
        super().__init__()
        self.init_spec       = init_spec
        self.graph_spec      = graph_spec
        self.graph_embedding = GNN(model_config, graph_spec=graph_spec)

        embedding_dim = model_config.policy_embedding_dim
        context_dim   = self.graph_embedding.context_dim

        self.vehicle_actor = nn.Sequential(
            self._layer_init(nn.Linear(2 * embedding_dim + context_dim, model_config.policy_actor_hidden_1), std=init_spec.hidden_gain, bias_const=init_spec.bias_const),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.policy_actor_hidden_1, model_config.policy_actor_hidden_2), std=init_spec.hidden_gain, bias_const=init_spec.bias_const),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.policy_actor_hidden_2, 1), std=init_spec.actor_head_gain, bias_const=init_spec.bias_const),
        )

        self.critic = nn.Sequential(
            self._layer_init(nn.Linear(context_dim, model_config.value_critic_hidden_1), std=init_spec.hidden_gain, bias_const=init_spec.bias_const),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.value_critic_hidden_1, model_config.value_critic_hidden_2), std=init_spec.hidden_gain, bias_const=init_spec.bias_const),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.value_critic_hidden_2, 1), std=init_spec.critic_head_gain, bias_const=init_spec.bias_const),
        )

    @property
    def device(self) -> torch.device:
        """Return the device the parameters live on."""
        return next(self.parameters()).device

    @staticmethod
    def _layer_init(layer: nn.Linear, std: float, bias_const: float) -> nn.Linear:
        """Initialise a linear layer with orthogonal weights of gain `std` and a constant bias."""
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every vehicle of every graph for its current job and estimate each graph's return.

        Args:
            batch : Batch of observation graphs; every graph marks exactly one job in `job.current`.

        Returns:
            The vehicle logits of shape (B, M_max), -inf where a graph has fewer than M_max vehicles, and the state values of shape (B,).
        """
        job_node            = self.graph_spec.job_node
        vehicle_node        = self.graph_spec.vehicle_node
        batch               = batch.to(self.device)
        embeddings, context = self.graph_embedding(batch)

        vehicle_batch = batch[vehicle_node].batch
        current       = embeddings[job_node][batch[job_node].current]
        actor_input   = torch.cat([embeddings[vehicle_node], current[vehicle_batch], context[vehicle_batch]], dim=-1)
        scores        = self.vehicle_actor(actor_input).squeeze(-1)

        logits, _ = to_dense_batch(scores, vehicle_batch, fill_value=self.init_spec.pad_fill, batch_size=batch.num_graphs)
        values    = self.critic(context).squeeze(-1)
        return logits, values

    @torch.no_grad()
    def act_batch(self, graphs: Sequence[HeteroData], greedy: bool = False, generators: Sequence[torch.Generator | None] | None = None) -> list[Decision]:
        """Pick a vehicle for the current job of every observation graph in one forward pass.

        Args:
            graphs     : Observation graphs from GraphBuilder, possibly of different fleet sizes.
            greedy     : Take the most probable vehicle, lowest index on ties, instead of sampling.
            generators : One CPU generator per graph driving its sample, None entries or None for the global torch generator.

        Returns:
            One Decision per graph with the chosen vehicle, its log-probability, the state value and every vehicle's probability.
        """
        vehicle_node   = self.graph_spec.vehicle_node
        logits, values = self.forward(Batch.from_data_list(list(graphs)))
        log_probs      = torch.log_softmax(logits.float(), dim=-1).cpu()
        values         = values.float().cpu()
        generators     = list(generators) if generators is not None else [None] * len(graphs)
        decisions      = []

        for row, graph in enumerate(graphs):
            row_log       = log_probs[row, :graph[vehicle_node].num_nodes]
            probabilities = row_log.exp()
            vehicle       = int(probabilities.argmax()) if greedy else int(torch.multinomial(probabilities, 1, generator=generators[row]))
            decisions.append(Decision(vehicle=vehicle, log_prob=float(row_log[vehicle]), value=float(values[row]), probabilities=probabilities.tolist()))

        return decisions

    def act(self, graph: HeteroData, greedy: bool = False, generator: torch.Generator | None = None) -> Decision:
        """Pick a vehicle for the current job of one observation graph; see `act_batch`."""
        return self.act_batch([graph], greedy=greedy, generators=[generator])[0]


class PolicyCheckpoint:
    """Writes and reads policy checkpoints; every checkpoint carries `training_state.task` and the model widths it was built with.

    A checkpoint is a dict with "model_state_dict", "training_state" (holding "task", "model" and whatever the trainer adds) and, when given, "optimizer_state_dict". Reading refuses any file whose task is not `TaskSpec.task`.
    """

    def __init__(self, keys: CheckpointKeys = CheckpointKeys(), task_spec: TaskSpec = TaskSpec()) -> None:
        """Keep the checkpoint key names and expected task marker."""
        self.keys      = keys
        self.task_spec = task_spec

    def save(self, policy: Policy, model_config: ModelConfig, filename: str, directory: str, training_state: Mapping[str, object] | None = None, optimizer: torch.optim.Optimizer | None = None) -> str:
        """Write the policy weights, the task marker, the model widths, the training state and the optimizer state; return the file path."""
        os.makedirs(directory, exist_ok=True)
        path  = os.path.join(directory, filename)
        state = {self.keys.task: self.task_spec.task, self.keys.model: asdict(model_config), **(training_state or {})}

        checkpoint : dict[str, object] = {self.keys.model_state_dict: policy.state_dict(), self.keys.training_state: state}
        if optimizer is not None:
            checkpoint[self.keys.optimizer_state_dict] = optimizer.state_dict()

        torch.save(checkpoint, path)
        return path

    def read(self, filename: str, directory: str, map_location: str | torch.device) -> dict[str, object]:
        """Load a checkpoint file and check its task marker.

        Raises:
            ValueError : When the file carries no training_state.task or a task other than assignment-v1.
        """
        path       = os.path.join(directory, filename)
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        state      = checkpoint.get(self.keys.training_state) or {}
        task       = state.get(self.keys.task)

        if task != self.task_spec.task:
            raise ValueError(f"{path} is not an {self.task_spec.task} checkpoint (training_state.task is {task!r}); it was written for another task and cannot be loaded, retrain the run")
        return checkpoint

    def load(self, policy: Policy, filename: str, directory: str, map_location: str | torch.device) -> dict[str, object]:
        """Load the weights of a checkpoint into an existing policy and return the checkpoint."""
        checkpoint = self.read(filename, directory, map_location)
        policy.load_state_dict(checkpoint[self.keys.model_state_dict])
        return checkpoint

    def restore(self, filename: str, directory: str, map_location: str | torch.device) -> tuple[Policy, dict[str, object]]:
        """Build a policy with the model widths stored in a checkpoint, load its weights and return it in eval mode with the checkpoint."""
        checkpoint = self.read(filename, directory, map_location)
        policy     = Policy(ModelConfig(**checkpoint[self.keys.training_state][self.keys.model])).to(map_location)
        policy.load_state_dict(checkpoint[self.keys.model_state_dict])
        return policy.eval(), checkpoint
