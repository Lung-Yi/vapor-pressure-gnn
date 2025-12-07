"""Graph Neural Network encoder for molecular graphs."""

from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import (
    GINConv,
    GATConv,
    GCNConv,
    global_add_pool,
    global_mean_pool,
    global_max_pool,
)
from loguru import logger


def get_gnn_layer(
    gnn_type: str,
    in_dim: int,
    out_dim: int,
) -> nn.Module:
    """Factory function for creating GNN layers.

    Args:
        gnn_type: Type of GNN layer ('gin', 'gat', 'gcn')
        in_dim: Input dimension
        out_dim: Output dimension

    Returns:
        GNN layer module

    Raises:
        ValueError: If gnn_type is not supported
    """
    gnn_type = gnn_type.lower()

    if gnn_type == "gin":
        # GIN (Graph Isomorphism Network) - recommended for molecules
        mlp = nn.Sequential(
            nn.Linear(in_dim, 2 * out_dim),
            nn.ReLU(),
            nn.Linear(2 * out_dim, out_dim)
        )
        return GINConv(mlp, train_eps=True)

    elif gnn_type == "gat":
        # GAT (Graph Attention Network)
        return GATConv(in_dim, out_dim, heads=4, concat=False)

    elif gnn_type == "gcn":
        # GCN (Graph Convolutional Network)
        return GCNConv(in_dim, out_dim)

    else:
        raise ValueError(
            f"Unsupported GNN type: {gnn_type}. "
            f"Supported types: 'gin', 'gat', 'gcn'"
        )


class GNNEncoder(nn.Module):
    """Graph Neural Network encoder for molecular graphs.

    This encoder processes molecular graphs through multiple GNN layers,
    applies batch normalization and dropout for regularization, and
    produces graph-level embeddings via global pooling.

    Args:
        atom_dim: Dimension of atom features
        bond_dim: Dimension of bond features (currently not used in message passing)
        hidden_dim: Hidden layer dimension
        num_layers: Number of GNN layers
        gnn_type: Type of GNN layer ('gin', 'gat', 'gcn')
        dropout: Dropout rate
        pooling: Global pooling method ('sum', 'mean', 'max')

    Raises:
        ValueError: If invalid pooling type or num_layers < 1
    """

    def __init__(
        self,
        atom_dim: int = 31,
        bond_dim: int = 12,
        hidden_dim: int = 256,
        num_layers: int = 4,
        gnn_type: Literal["gin", "gat", "gcn"] = "gin",
        dropout: float = 0.1,
        pooling: Literal["sum", "mean", "max"] = "sum",
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        self.dropout = dropout
        self.pooling = pooling

        # Input projection layer
        self.input_proj = nn.Linear(atom_dim, hidden_dim)

        # GNN layers
        self.gnn_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for layer_idx in range(num_layers):
            # For the first layer, input is hidden_dim (from input_proj)
            # For subsequent layers, both input and output are hidden_dim
            gnn_layer = get_gnn_layer(gnn_type, hidden_dim, hidden_dim)
            self.gnn_layers.append(gnn_layer)

            # Batch normalization after each GNN layer
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Global pooling function
        if pooling == "sum":
            self.pool = global_add_pool
        elif pooling == "mean":
            self.pool = global_mean_pool
        elif pooling == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(
                f"Unsupported pooling type: {pooling}. "
                f"Supported types: 'sum', 'mean', 'max'"
            )

        logger.info(
            f"Initialized GNNEncoder: {gnn_type.upper()}, "
            f"{num_layers} layers, hidden_dim={hidden_dim}, "
            f"pooling={pooling}, dropout={dropout}"
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
    ) -> Tensor:
        """Forward pass through GNN layers.

        Args:
            x: Node features [num_nodes, atom_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, bond_dim] (currently unused)
            batch: Batch assignment vector [num_nodes]

        Returns:
            mol_embedding: Graph-level embeddings [batch_size, hidden_dim]
        """
        # Project input features to hidden dimension
        h = self.input_proj(x)  # [num_nodes, hidden_dim]
        h = F.relu(h)

        # Apply GNN layers
        for layer_idx, (gnn_layer, batch_norm) in enumerate(
            zip(self.gnn_layers, self.batch_norms)
        ):
            # GNN layer
            h_new = gnn_layer(h, edge_index)

            # Batch normalization
            h_new = batch_norm(h_new)

            # ReLU activation
            h_new = F.relu(h_new)

            # Residual connection (skip connection) if not first layer
            if layer_idx > 0:
                h = h + h_new  # Residual connection
            else:
                h = h_new

            # Dropout
            h = F.dropout(h, p=self.dropout, training=self.training)

        # Global pooling to get graph-level representation
        mol_embedding = self.pool(h, batch)  # [batch_size, hidden_dim]

        return mol_embedding

    def __repr__(self) -> str:
        """String representation of the encoder."""
        return (
            f"{self.__class__.__name__}("
            f"gnn_type={self.gnn_type}, "
            f"num_layers={self.num_layers}, "
            f"hidden_dim={self.hidden_dim}, "
            f"pooling={self.pooling})"
        )
