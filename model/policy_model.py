"""Single-head policy of the assignment-v1 task: a categorical over the fleet for the current job, a critic, and the checkpoint format that carries the task marker."""

import os
from dataclasses import asdict, dataclass
from typing      import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, HeteroData # type: ignore
from torch_geometric.utils import to_dense_batch # type: ignore

from configuration.model import ModelConfig
from core.shared         import AssignmentEnvironment
from .gnn_model          import GNN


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
    probabilities : List[float]


class Policy(nn.Module):
    """Scores every vehicle for the current job and estimates the return still to come.

    The logit of vehicle i is MLP([vehicle embedding i, current-job embedding, graph context]); the critic is MLP(graph context). Graphs of a batch may hold different fleet sizes, so the logits come back padded with -inf to the largest fleet of the batch.

    Attributes:
        graph_embedding : GNN encoding the observation graphs.
        vehicle_actor   : MLP scoring one vehicle for the current job.
        critic          : MLP estimating the return from the graph context.
    """

    def __init__(self, model_config: ModelConfig):
        """Build the encoder, the vehicle actor and the critic from the model widths."""
        super().__init__()
        self.graph_embedding = GNN(model_config)

        embedding_dim = model_config.policy_embedding_dim
        context_dim   = self.graph_embedding.context_dim

        self.vehicle_actor = nn.Sequential(
            self._layer_init(nn.Linear(2 * embedding_dim + context_dim, model_config.policy_actor_hidden_1)),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.policy_actor_hidden_1, model_config.policy_actor_hidden_2)),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.policy_actor_hidden_2, 1), std=0.01),
        )

        self.critic = nn.Sequential(
            self._layer_init(nn.Linear(context_dim, model_config.value_critic_hidden_1)),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.value_critic_hidden_1, model_config.value_critic_hidden_2)),
            nn.Tanh(),
            self._layer_init(nn.Linear(model_config.value_critic_hidden_2, 1), std=1.0),
        )

    @staticmethod
    def _layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
        """Initialise a linear layer with orthogonal weights of gain `std` and a constant bias."""
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

    @property
    def device(self) -> torch.device:
        """Return the device the parameters live on."""
        return next(self.parameters()).device

    def forward(self, batch: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score every vehicle of every graph for its current job and estimate each graph's return.

        Args:
            batch : Batch of observation graphs; every graph marks exactly one job in `job.current`.

        Returns:
            The vehicle logits of shape (B, M_max), -inf where a graph has fewer than M_max vehicles, and the state values of shape (B,).
        """
        batch               = batch.to(self.device)
        embeddings, context = self.graph_embedding(batch)

        vehicle_batch = batch["vehicle"].batch
        current       = embeddings["job"][batch["job"].current]
        actor_input   = torch.cat([embeddings["vehicle"], current[vehicle_batch], context[vehicle_batch]], dim=-1)
        scores        = self.vehicle_actor(actor_input).squeeze(-1)

        logits, _ = to_dense_batch(scores, vehicle_batch, fill_value=float("-inf"), batch_size=batch.num_graphs)
        values    = self.critic(context).squeeze(-1)
        return logits, values

    @torch.no_grad()
    def act_batch(self, graphs: List[HeteroData], greedy: bool = False, generators: Optional[List[Optional[torch.Generator]]] = None) -> List[Decision]:
        """Pick a vehicle for the current job of every observation graph in one forward pass.

        Args:
            graphs     : Observation graphs from GraphBuilder, possibly of different fleet sizes.
            greedy     : Take the most probable vehicle, lowest index on ties, instead of sampling.
            generators : One CPU generator per graph driving its sample, None entries or None for the global torch generator.

        Returns:
            One Decision per graph with the chosen vehicle, its log-probability, the state value and every vehicle's probability.
        """
        logits, values = self.forward(Batch.from_data_list(graphs))
        log_probs      = torch.log_softmax(logits.float(), dim=-1).cpu()
        values         = values.float().cpu()
        generators     = generators or [None] * len(graphs)
        decisions      = []

        for row, graph in enumerate(graphs):
            row_log       = log_probs[row, :graph["vehicle"].num_nodes]
            probabilities = row_log.exp()
            vehicle       = int(probabilities.argmax()) if greedy else int(torch.multinomial(probabilities, 1, generator=generators[row]))
            decisions.append(Decision(vehicle=vehicle, log_prob=float(row_log[vehicle]), value=float(values[row]), probabilities=probabilities.tolist()))

        return decisions

    def act(self, graph: HeteroData, greedy: bool = False, generator: Optional[torch.Generator] = None) -> Decision:
        """Pick a vehicle for the current job of one observation graph; see `act_batch`."""
        return self.act_batch([graph], greedy=greedy, generators=[generator])[0]


class PolicyCheckpoint:
    """Writes and reads policy checkpoints; every checkpoint carries `training_state.task` and the model widths it was built with.

    A checkpoint is a dict with "model_state_dict", "training_state" (holding "task", "model" and whatever the trainer adds) and, when given, "optimizer_state_dict". Reading refuses any file whose task is not `AssignmentEnvironment.TASK`.
    """

    def save(self, policy: Policy, model_config: ModelConfig, filename: str, directory: str, training_state: Optional[dict] = None, optimizer: Optional[torch.optim.Optimizer] = None) -> str:
        """Write the policy weights, the task marker, the model widths, the training state and the optimizer state; return the file path."""
        os.makedirs(directory, exist_ok=True)
        path  = os.path.join(directory, filename)
        state = {"task": AssignmentEnvironment.TASK, "model": asdict(model_config), **(training_state or {})}

        checkpoint = {"model_state_dict": policy.state_dict(), "training_state": state}
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        torch.save(checkpoint, path)
        return path

    def read(self, filename: str, directory: str, map_location) -> dict:
        """Load a checkpoint file and check its task marker.

        Raises:
            ValueError : When the file carries no training_state.task or a task other than assignment-v1.
        """
        path       = os.path.join(directory, filename)
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        state      = checkpoint.get("training_state") or {}
        task       = state.get("task")

        if task != AssignmentEnvironment.TASK:
            raise ValueError(f"{path} is not an {AssignmentEnvironment.TASK} checkpoint (training_state.task is {task!r}); it was written for another task and cannot be loaded, retrain the run")
        return checkpoint

    def load(self, policy: Policy, filename: str, directory: str, map_location) -> dict:
        """Load the weights of a checkpoint into an existing policy and return the checkpoint."""
        checkpoint = self.read(filename, directory, map_location)
        policy.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint

    def restore(self, filename: str, directory: str, map_location) -> Tuple[Policy, dict]:
        """Build a policy with the model widths stored in a checkpoint, load its weights and return it in eval mode with the checkpoint."""
        checkpoint = self.read(filename, directory, map_location)
        policy     = Policy(ModelConfig(**checkpoint["training_state"]["model"])).to(map_location)
        policy.load_state_dict(checkpoint["model_state_dict"])
        return policy.eval(), checkpoint
