"""Heterogeneous graph encoder of the assignment-v1 observation: job and vehicle nodes, GATv2 message passing with residual connections."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch # type: ignore
from torch_geometric.nn import GATv2Conv, HeteroConv, global_mean_pool # type: ignore

from core.shared.graph import GraphBuilder


class GNN(nn.Module):
    """Embeds every job and vehicle node of a batch of observation graphs and pools a context vector per graph.

    Each layer runs one GATv2 convolution per relation of `GraphBuilder.RELATIONS`, edge features included, sums the messages per node type, adds a residual projection of the previous embedding and applies a leaky ReLU. The context of a graph concatenates the mean job embedding, the mean vehicle embedding and the encoded graph-level features.

    Attributes:
        encoders        : Linear input encoders per node type.
        context_encoder : Linear encoder of the graph-level features.
        convs           : HeteroConv layers, one per message-passing step.
        residuals       : Residual projections per layer and node type.
        context_dim     : Width of the pooled context vector.
    """

    def __init__(self, model_config):
        """Build the encoders and the message-passing stack from the model widths; input widths come from GraphBuilder."""
        super().__init__()
        hidden = model_config.policy_gnn_hidden_channels
        out    = model_config.policy_embedding_dim

        self.encoders = nn.ModuleDict({
            "job"     : nn.Linear(GraphBuilder.JOB_DIM, hidden),
            "vehicle" : nn.Linear(GraphBuilder.VEHICLE_DIM, hidden),
        })
        self.context_encoder = nn.Linear(GraphBuilder.CONTEXT_DIM, model_config.context_embedding_dim)

        self.convs     = nn.ModuleList()
        self.residuals = nn.ModuleList()

        for layer_index in range(model_config.gnn_num_layers):
            in_dim  = hidden
            out_dim = out if layer_index == model_config.gnn_num_layers - 1 else hidden
            self.convs.append(self._build_conv(in_dim, out_dim))
            self.residuals.append(self._build_residual(in_dim, out_dim))

        self.activation  = nn.LeakyReLU(0.01)
        self.context_dim = 2 * out + model_config.context_embedding_dim

    def _build_conv(self, in_dim: int, out_dim: int) -> HeteroConv:
        """Return one HeteroConv with a GATv2 convolution per relation."""
        convs = {relation: GATv2Conv((in_dim, in_dim), out_dim, heads=1, concat=False, add_self_loops=False, edge_dim=GraphBuilder.EDGE_DIM) for relation in GraphBuilder.RELATIONS}
        return HeteroConv(convs, aggr="sum")

    def _build_residual(self, in_dim: int, out_dim: int) -> nn.ModuleDict:
        """Return the residual map per node type: identity when the widths match, a linear projection otherwise."""
        if in_dim == out_dim:
            return nn.ModuleDict({"job": nn.Identity(), "vehicle": nn.Identity()})
        return nn.ModuleDict({"job": nn.Linear(in_dim, out_dim), "vehicle": nn.Linear(in_dim, out_dim)})

    def _combine(self, embeddings, messages, residual):
        """Add each node type's messages to its residual projection and apply the activation."""
        return {node_type: self.activation(residual[node_type](features) + messages[node_type]) for node_type, features in embeddings.items()}

    def forward(self, batch: Batch) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Embed the nodes and pool the context of every graph of the batch.

        Args:
            batch : Batch of observation graphs from GraphBuilder.

        Returns:
            The node embeddings {"job": (N, E), "vehicle": (M, E)} over all graphs of the batch and the context of shape (B, context_dim).
        """
        edge_attr  = {relation: batch[relation].edge_attr for relation in batch.edge_types}
        embeddings = {node_type: self.activation(encoder(batch[node_type].x)) for node_type, encoder in self.encoders.items()}

        for conv, residual in zip(self.convs, self.residuals):
            messages   = conv(embeddings, batch.edge_index_dict, edge_attr_dict=edge_attr)
            embeddings = self._combine(embeddings, messages, residual)

        size    = batch.num_graphs
        context = torch.cat([global_mean_pool(embeddings["job"], batch["job"].batch, size=size), global_mean_pool(embeddings["vehicle"], batch["vehicle"].batch, size=size), self.activation(self.context_encoder(batch.context))], dim=-1)
        return embeddings, context
