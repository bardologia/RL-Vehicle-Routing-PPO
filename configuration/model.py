"""Policy and critic neural network architecture configuration."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Widths and depth of the policy network; the input widths come from the observation graph builder.

    Attributes:
        gnn_num_layers             : Number of heterogeneous GATv2 message-passing layers.
        policy_gnn_hidden_channels : Width of the node embeddings inside the message-passing stack.
        policy_embedding_dim       : Width of the node embeddings the last message-passing layer emits.
        context_embedding_dim      : Width of the encoded graph-level context features.
        policy_actor_hidden_1      : Width of the first hidden layer of the vehicle actor.
        policy_actor_hidden_2      : Width of the second hidden layer of the vehicle actor.
        value_critic_hidden_1      : Width of the first hidden layer of the critic.
        value_critic_hidden_2      : Width of the second hidden layer of the critic.
    """

    gnn_num_layers             : int = 2
    policy_gnn_hidden_channels : int = 64
    policy_embedding_dim       : int = 64
    context_embedding_dim      : int = 32

    policy_actor_hidden_1 : int = 128
    policy_actor_hidden_2 : int = 64
    value_critic_hidden_1 : int = 64
    value_critic_hidden_2 : int = 64
