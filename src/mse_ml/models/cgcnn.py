"""Crystal Graph Convolutional Neural Network (CGCNN-style) built on PyG MessagePassing."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing, global_mean_pool


class CGCNNConv(MessagePassing):
    """Edge-conditioned gated crystal graph convolution (Xie & Grossman, PRL 2018).

    Uses LayerNorm (rather than BatchNorm1d) so message aggregation is strictly invariant
    to batch size and periodic supercell replication in both train() and eval() modes.
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(aggr="add")
        # Note: never overwrite MessagePassing.node_dim (axis index 0)!
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.fc_full = nn.Linear(2 * hidden_dim + edge_dim, 2 * hidden_dim)
        self.norm_gate = nn.LayerNorm(hidden_dim)
        self.norm_core = nn.LayerNorm(hidden_dim)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return x + self.dropout(self.norm_out(agg))

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        z_ij = torch.cat([x_i, x_j, edge_attr], dim=-1)
        gate, core = self.fc_full(z_ij).chunk(2, dim=-1)
        return torch.sigmoid(self.norm_gate(gate)) * F.silu(self.norm_core(core))


class CrystalGraphConvNet(nn.Module):
    """3D periodic crystal GNN with Gaussian RBF edge embedding and intensive mean pooling."""

    def __init__(
        self,
        node_in_dim: int = 11,
        edge_in_dim: int = 40,
        hidden_dim: int = 128,
        edge_dim: int = 64,
        n_conv: int = 3,
        dropout: float = 0.1,
        use_z_embedding: bool = True,
        max_z: int = 118,
    ) -> None:
        super().__init__()
        self.use_z_embedding = bool(use_z_embedding)
        self.node_proj = nn.Linear(node_in_dim, hidden_dim)
        if self.use_z_embedding:
            self.z_emb = nn.Embedding(max_z + 1, hidden_dim)
            nn.init.normal_(self.z_emb.weight, mean=0.0, std=0.02)
        else:
            self.z_emb = None

        self.node_norm = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.convs = nn.ModuleList(
            [CGCNNConv(hidden_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout) for _ in range(n_conv)]
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data: Data | Batch) -> torch.Tensor:
        h = self.node_proj(data.x)
        if self.z_emb is not None and hasattr(data, "z") and data.z is not None:
            z_clamped = torch.clamp(data.z, min=0, max=self.z_emb.num_embeddings - 1)
            h = h + self.z_emb(z_clamped)
        h = self.node_norm(h)

        e = self.edge_encoder(data.edge_attr)
        for conv in self.convs:
            h = conv(h, data.edge_index, e)

        batch_idx = getattr(data, "batch", None)
        if batch_idx is None:
            batch_idx = torch.zeros(h.size(0), dtype=torch.long, device=h.device)

        # Intensive property pooling ensures 2x2x2 supercells yield the same prediction
        pooled = global_mean_pool(h, batch_idx)
        return self.readout(pooled).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
