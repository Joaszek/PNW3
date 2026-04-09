import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, SAGEConv, GINConv, global_mean_pool

class EdgeProjection(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )

    def forward(self, edge_attr):
        return self.proj(edge_attr)

# class AttentionPooling(nn.Module):
#     def __init__(self, hidden_dim):
#         super().__init__()
#         self.att = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim // 2),
#             nn.Tanh(),
#             nn.Linear(hidden_dim // 2, 1)
#         )
#
#     def forward(self, x, batch, node_weights=None):
#         att_scores = self.att(x)
#
#         if node_weights is not None:
#             att_scores = att_scores + torch.log(node_weights + 1e-8)
#
#         max_scores, _ = scatter_max(att_scores, batch, dim=0)
#         att_scores = att_scores - max_scores[batch]
#         att_weights = torch.exp(att_scores)
#
#         sum_weights = scatter_add(att_weights, batch, dim=0)[batch]
#         att_weights =att_weights / (sum_weights + 1e-8)
#
#         weighted_x = x * att_weights
#         out = scatter_add(weighted_x, batch, dim=0)
#
#         return out

class GATv2Block(nn.Module):
    def __init__(self, in_dim, out_dim, heads, edge_dim, dropout):
        super().__init__()
        assert out_dim % heads == 0, "For GATv2 with concat=True, out_dim must be divisible by heads"
        self.out_dim = out_dim

        self.conv = GATv2Conv(
            in_channels=in_dim,
            out_channels=out_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True
        )
        self.norm = nn.LayerNorm(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        x = self.conv(x, edge_index, edge_attr)
        if x.size(-1) != self.out_dim:
            raise RuntimeError(f"GATv2Block output dim mismatch: expected {self.out_dim}, got {x.size(-1)}")
        x = self.norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class SAGEBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        assert out_dim % in_dim == 0

        self.conv = SAGEConv(
            in_channels=in_dim,
            out_channels=out_dim
        )
        self.norm = nn.LayerNorm(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class SAGEEdgeBlock(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, dropout):
        super().__init__()
        self.conv = SAGEConv(in_dim + edge_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        target_nodes = edge_index[1]
        num_nodes = x.size(0)
        edge_dim = edge_attr.size(-1)

        agg_edge = torch.zeros(num_nodes, edge_dim, device=x.device, dtype=x.dtype)
        agg_edge.index_add_(0, target_nodes, edge_attr)

        deg = torch.bincount(target_nodes, minlength=num_nodes).to(x.device).unsqueeze(-1)
        deg = deg.clamp(min=1).to(x.dtype)
        agg_edge = agg_edge / deg

        x_cat = torch.cat([x, agg_edge], dim=-1)

        x = self.conv(x_cat, edge_index)
        x = self.norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class GINBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.conv = GINConv(mlp, train_eps=True)
        self.norm = nn.LayerNorm(out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None):
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class EllipticGNN(nn.Module):
    def __init__(self, node_feat_dim, edge_feat_dim, hidden_dim, num_layers,
                 heads, edge_proj_dim, num_classes, dropout, conv_type="gatv2", expansion_node_weight=1.0):
        super().__init__()
        assert num_layers >= 1
        assert conv_type in ("gatv2", "sage", "sage_edge", "gin"), f"Unknown conv_type: {conv_type}"

        self.conv_type = conv_type
        self.uses_edge_features = conv_type in ("gatv2", "sage_edge")

        self.input_proj = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        if self.uses_edge_features:
            self.edge_proj = nn.Sequential(
                nn.Linear(edge_feat_dim, edge_proj_dim),
                nn.LayerNorm(edge_proj_dim),
                nn.ReLU()
            )
        else:
            self.edge_proj = None

        self.conv_layers = nn.ModuleList()
        for _ in range(num_layers):
            if conv_type == "gatv2":
                assert hidden_dim % heads == 0
                self.conv_layers.append(
                    GATv2Block(
                        in_dim=hidden_dim,
                        out_dim=hidden_dim,
                        heads=heads,
                        edge_dim=edge_proj_dim,
                        dropout=dropout
                    )
                )
            elif conv_type == "sage":
                self.conv_layers.append(SAGEBlock(hidden_dim, hidden_dim, dropout))
            elif conv_type == "sage_edge":
                self.conv_layers.append(SAGEEdgeBlock(hidden_dim, hidden_dim, edge_proj_dim, dropout))
            elif conv_type == "gin":
                self.conv_layers.append(GINBlock(hidden_dim, hidden_dim, dropout))

        # Prosty head: pooling -> linear
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x = self.input_proj(data.x)
        edge_index = data.edge_index
        batch = data.batch

        if self.uses_edge_features:
            edge_attr = self.edge_proj(data.edge_attr)
        else:
            edge_attr = None

        # Bez residuali i bez JK: czysty stack warstw
        for conv_block in self.conv_layers:
            x = conv_block(x, edge_index, edge_attr)

        x = global_mean_pool(x, batch)
        logits = self.classifier(x)
        return logits

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
