"""Heterogeneous graph encoder of the assignment-v1 observation: job and vehicle nodes, GATv2 message passing with residual connections."""

from collections.abc import Mapping
from dataclasses     import dataclass

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn   import GATv2Conv, HeteroConv, global_mean_pool

from configuration.model import ModelConfig
from core.shared.graph   import GraphSpec


@dataclass(frozen=True)
class GnnSpec:
    """Fixed architectural constants of the heterogeneous GATv2 encoder.

    Attributes:
        negative_slope : Negative slope of the LeakyReLU activation.
        heads          : Number of attention heads per GATv2 layer.
        aggr           : Aggregation mode across relations in HeteroConv.
    """

    negative_slope : float = 0.01
    heads          : int   = 1
    aggr           : str   = "sum"


class GNN(nn.Module):
    """Embeds every job and vehicle node of a batch of observation graphs and pools a context vector per graph.

    Each layer runs one GATv2 convolution per relation of `GraphSpec.relations`, edge features included, sums the messages per node type, adds a residual projection of the previous embedding and applies a leaky ReLU. The context of a graph concatenates the mean job embedding, the mean vehicle embedding and the encoded graph-level features.

    Attributes:
        graph_spec      : GraphSpec defining node types, feature widths and relations.
        gnn_spec        : GnnSpec defining fixed message-passing constants.
        encoders        : Linear input encoders per node type.
        context_encoder : Linear encoder of the graph-level features.
        convs           : HeteroConv layers, one per message-passing step.
        residuals       : Residual projections per layer and node type.
        activation      : LeakyReLU activation shared across encoders and layers.
        context_dim     : Width of the pooled context vector.
    """

    def __init__(self, model_config: ModelConfig, graph_spec: GraphSpec = GraphSpec(), gnn_spec: GnnSpec = GnnSpec()) -> None:
        """Build the encoders and the message-passing stack from the model widths; input widths come from GraphSpec."""
        super().__init__()
        self.graph_spec = graph_spec
        self.gnn_spec   = gnn_spec

        hidden = model_config.policy_gnn_hidden_channels
        out    = model_config.policy_embedding_dim

        self.encoders = nn.ModuleDict({
            graph_spec.job_node     : nn.Linear(graph_spec.job_dim, hidden),
            graph_spec.vehicle_node : nn.Linear(graph_spec.vehicle_dim, hidden),
        })
        self.context_encoder = nn.Linear(graph_spec.context_dim, model_config.context_embedding_dim)

        self.convs     = nn.ModuleList()
        self.residuals = nn.ModuleList()

        for layer_index in range(model_config.gnn_num_layers):
            in_dim  = hidden
            out_dim = out if layer_index == model_config.gnn_num_layers - 1 else hidden
            self.convs.append(self._build_conv(in_dim, out_dim))
            self.residuals.append(self._build_residual(in_dim, out_dim))

        self.activation  = nn.LeakyReLU(gnn_spec.negative_slope)
        self.context_dim = 2 * out + model_config.context_embedding_dim

    def _build_conv(self, in_dim: int, out_dim: int) -> HeteroConv:
        """Return one HeteroConv with a GATv2 convolution per relation."""
        convs = {
            relation: GATv2Conv((in_dim, in_dim), out_dim, heads=self.gnn_spec.heads, concat=False, add_self_loops=False, edge_dim=self.graph_spec.edge_dim)
            for relation in self.graph_spec.relations
        }
        return HeteroConv(convs, aggr=self.gnn_spec.aggr)

    def _build_residual(self, in_dim: int, out_dim: int) -> nn.ModuleDict:
        """Return the residual map per node type: identity when the widths match, a linear projection otherwise."""
        if in_dim == out_dim:
            return nn.ModuleDict({self.graph_spec.job_node: nn.Identity(), self.graph_spec.vehicle_node: nn.Identity()})
        return nn.ModuleDict({self.graph_spec.job_node: nn.Linear(in_dim, out_dim), self.graph_spec.vehicle_node: nn.Linear(in_dim, out_dim)})

    def _combine(self, embeddings: Mapping[str, torch.Tensor], messages: Mapping[str, torch.Tensor], residual: nn.ModuleDict) -> dict[str, torch.Tensor]:
        """Add each node type's messages to its residual projection and apply the activation."""
        return {node_type: self.activation(residual[node_type](features) + messages[node_type]) for node_type, features in embeddings.items()}

    def forward(self, batch: Batch) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Embed the nodes and pool the context of every graph of the batch.

        Args:
            batch : Batch of observation graphs from GraphBuilder.

        Returns:
            The node embeddings {"job": (N, E), "vehicle": (M, E)} over all graphs of the batch and the context of shape (B, context_dim).
        """
        job_node     = self.graph_spec.job_node
        vehicle_node = self.graph_spec.vehicle_node
        edge_attr    = {relation: batch[relation].edge_attr for relation in batch.edge_types}
        embeddings   = {node_type: self.activation(encoder(batch[node_type].x)) for node_type, encoder in self.encoders.items()}

        for conv, residual in zip(self.convs, self.residuals):
            messages   = conv(embeddings, batch.edge_index_dict, edge_attr_dict=edge_attr)
            embeddings = self._combine(embeddings, messages, residual)

        size    = batch.num_graphs
        context = torch.cat([global_mean_pool(embeddings[job_node], batch[job_node].batch, size=size), global_mean_pool(embeddings[vehicle_node], batch[vehicle_node].batch, size=size), self.activation(self.context_encoder(batch.context))], dim=-1)
        return embeddings, context
