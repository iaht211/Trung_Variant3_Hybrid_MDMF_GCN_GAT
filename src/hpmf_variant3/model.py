from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
        nn.ReLU(),
    )


class HPMFVariant3(nn.Module):
    def __init__(
        self,
        num_mirna: int,
        num_disease: int,
        feature_dim: int,
        node_profile_dim: int,
        hidden: int = 128,
        embed: int = 64,
        mdmf_dim: int = 64,
        dropout: float = 0.25,
        decoder: str = "hybrid",
        graph_residual: bool = False,
    ):
        super().__init__()
        self.num_mirna = num_mirna
        self.num_disease = num_disease
        self.decoder_type = decoder
        self.graph_residual = graph_residual
        self.feature_encoder = mlp(feature_dim, hidden, embed, dropout)
        self.m_latent = nn.Embedding(num_mirna, mdmf_dim)
        self.d_latent = nn.Embedding(num_disease, mdmf_dim)
        self.mdmf_pair = mlp(mdmf_dim * 4, hidden, embed, dropout)
        self.node_proj = nn.Linear(node_profile_dim, embed)
        self.gcn1 = nn.Linear(embed, hidden)
        self.gcn2 = nn.Linear(hidden, embed)
        self.gcn_res = nn.Linear(embed, embed)
        self.gat_q = nn.Linear(embed, embed)
        self.gat_k = nn.Linear(embed, embed)
        self.gat_v = nn.Linear(embed, embed)
        self.gat_res = nn.Linear(embed, embed)
        self.graph_norm = nn.LayerNorm(embed)
        self.gcn_pair = mlp(embed * 4, hidden, embed, dropout)
        self.gat_pair = mlp(embed * 4, hidden, embed, dropout)
        self.hybrid_gate = nn.Sequential(nn.Linear(embed * 3 + 5, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 3))
        self.pair_gate = nn.Sequential(nn.Linear(embed * 2 + 5, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))
        self.decoder = nn.Sequential(nn.Linear(embed + 5, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.feature_head = nn.Linear(embed + 5, 1)
        self.mdmf_head = nn.Linear(embed + 5, 1)
        self.gcn_head = nn.Linear(embed + 5, 1)
        self.gat_head = nn.Linear(embed + 5, 1)
        self.graph_head = nn.Linear(embed + 5, 1)
        self.mdmf_scale = nn.Parameter(torch.tensor(1.0))
        self.graph_scale = nn.Parameter(torch.tensor(1.0))
        self.logit_mixer = nn.Sequential(nn.Linear(4 + 5, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 4))

    @staticmethod
    def _pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a, b, a * b, torch.abs(a - b)], dim=1)

    @staticmethod
    def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum(dim=1) / (a.shape[1] ** 0.5)

    def _gcn(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = adj @ x
        h = F.relu(self.gcn1(h))
        h = adj @ h
        h = F.relu(self.gcn2(h))
        if self.graph_residual:
            h = self.graph_norm(h + self.gcn_res(x))
        return h

    def _gat(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        q, k, v = self.gat_q(x), self.gat_k(x), self.gat_v(x)
        logits = (q @ k.T) / (x.shape[1] ** 0.5)
        logits = logits.masked_fill(adj <= 0, -1e9)
        attn = torch.softmax(logits, dim=1)
        h = F.elu(attn @ v)
        if self.graph_residual:
            h = self.graph_norm(h + self.gat_res(x))
        return h

    def forward(self, pair_idx: torch.Tensor, x_feat: torch.Tensor, degree_feat: torch.Tensor, node_profiles: torch.Tensor, adj: torch.Tensor):
        m = pair_idx[:, 0]
        d = pair_idx[:, 1]
        dm = self.num_mirna + d
        z_feat = self.feature_encoder(x_feat)
        u, v = self.m_latent(m), self.d_latent(d)
        z_mdmf = self.mdmf_pair(self._pair(u, v))
        x0 = F.relu(self.node_proj(node_profiles))
        hgcn = self._gcn(x0, adj)
        hgat = self._gat(x0, adj)
        z_gcn = self.gcn_pair(self._pair(hgcn[m], hgcn[dm]))
        z_gat = self.gat_pair(self._pair(hgat[m], hgat[dm]))
        gamma = torch.softmax(self.hybrid_gate(torch.cat([z_mdmf, z_gcn, z_gat, degree_feat], dim=1)), dim=1)
        z_graph = gamma[:, 0:1] * z_mdmf + gamma[:, 1:2] * z_gcn + gamma[:, 2:3] * z_gat
        alpha = torch.softmax(self.pair_gate(torch.cat([z_feat, z_graph, degree_feat], dim=1)), dim=1)
        z = alpha[:, 0:1] * z_feat + alpha[:, 1:2] * z_graph

        logits_mlp = self.decoder(torch.cat([z, degree_feat], dim=1)).squeeze(1)
        logits_feature = self.feature_head(torch.cat([z_feat, degree_feat], dim=1)).squeeze(1)
        logits_mdmf_dot = self._dot(u, v)
        logits_mdmf = self.mdmf_head(torch.cat([z_mdmf, degree_feat], dim=1)).squeeze(1) + self.mdmf_scale * logits_mdmf_dot
        logits_gcn = self.gcn_head(torch.cat([z_gcn, degree_feat], dim=1)).squeeze(1) + self.graph_scale * self._dot(hgcn[m], hgcn[dm])
        logits_gat = self.gat_head(torch.cat([z_gat, degree_feat], dim=1)).squeeze(1) + self.graph_scale * self._dot(hgat[m], hgat[dm])
        logits_graph = self.graph_head(torch.cat([z_graph, degree_feat], dim=1)).squeeze(1)

        if self.decoder_type == "mlp":
            logits = logits_mlp
            mix = None
        elif self.decoder_type == "dot":
            logits = (logits_mdmf + logits_gcn + logits_gat) / 3.0
            mix = None
        else:
            components = torch.stack([logits_mlp, logits_mdmf, logits_gcn, logits_gat], dim=1)
            mix = torch.softmax(self.logit_mixer(torch.cat([components, degree_feat], dim=1)), dim=1)
            logits = (mix * components).sum(dim=1)

        return {
            "logits": logits,
            "score": torch.sigmoid(logits),
            "gamma": gamma,
            "alpha": alpha,
            "mix": mix,
            "logits_feature": logits_feature,
            "logits_mdmf": logits_mdmf,
            "logits_mdmf_dot": logits_mdmf_dot,
            "logits_gcn": logits_gcn,
            "logits_gat": logits_gat,
            "logits_graph": logits_graph,
            "logits_mlp": logits_mlp,
        }
