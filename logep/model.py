"""Sequence-based LoGEP architecture for multitrait crop prediction."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class GenomicPositionalEncoding(nn.Module):





    def __init__(self, d_model, max_len=128):
        super().__init__()
        self.d_model = d_model

        self.register_buffer('pe', self._build_pe(max_len), persistent=False)

    def _build_pe(self, length):
        pe = torch.zeros(length, self.d_model)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0).transpose(1, 2)

    def forward(self, x):

        L = x.size(2)


        if L > self.pe.size(2):
            new_pe = self._build_pe(L).to(x.device)
            self.pe = new_pe


        x = x + self.pe[:, :, :L]
        return x

class SEBlock1D(nn.Module):

    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class AdaptiveFPNFusion1D(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.reduce = ConvNormAct1D(in_channels, out_channels, 1, 1, 0)
        self.se = SEBlock1D(out_channels)

    def forward(self, low_res, high_res_up):
        fused = torch.cat([low_res, high_res_up], dim=1)
        reduced = self.reduce(fused)
        return self.se(reduced)

class ConvNormAct1D(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, k, s, p, bias=False)
        self.norm = nn.BatchNorm1d(out_c)
        self.act = nn.SiLU(inplace=True)
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class ELANBlock1D(nn.Module):
    def __init__(self, in_c, out_c, e=0.5):
        super().__init__()
        hid_c = int(in_c * e)
        self.cv1 = ConvNormAct1D(in_c, hid_c, 1, 1, 0)
        self.cv2 = ConvNormAct1D(in_c, hid_c, 1, 1, 0)
        self.cv3 = ConvNormAct1D(hid_c, hid_c, 3, 1, 1)
        self.cv4 = ConvNormAct1D(hid_c, hid_c, 3, 1, 1)
        self.cv_out = ConvNormAct1D(hid_c * 4, out_c, 1, 1, 0)

    def forward(self, x):
        x1 = self.cv1(x)
        x2 = self.cv2(x)
        x3 = self.cv3(x2)
        x4 = self.cv4(x3)
        return self.cv_out(torch.cat([x1, x2, x3, x4], dim=1))

class LocalHypergraph(nn.Module):
    def __init__(self, channels, window_size=11):
        super().__init__()
        self.window_size = window_size
        self.node_proj = nn.Conv1d(channels, channels, 1)
        self.edge_proj = nn.Conv1d(channels, channels, 1)

        self.local_agg = nn.Conv1d(channels, channels, kernel_size=window_size,
                                   padding=window_size//2, groups=channels, bias=False)
        self.local_bcast = nn.Conv1d(channels, channels, kernel_size=window_size,
                                     padding=window_size//2, groups=channels, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        n_feat = self.node_proj(x)
        local_edges = self.act(self.local_agg(n_feat))

        e_feat = self.edge_proj(local_edges)
        out_nodes = self.local_bcast(e_feat)

        return self.act(self.norm(x + out_nodes))

class GlobalHypergraph(nn.Module):
    def __init__(self, in_channels, num_hyperedges=16):
        super().__init__()
        self.num_hyperedges = num_hyperedges
        self.hyperedge_queries = nn.Parameter(torch.randn(1, num_hyperedges, in_channels))
        self.node_proj = nn.Linear(in_channels, in_channels)
        self.edge_proj = nn.Linear(in_channels, in_channels)
        self.act = nn.SiLU(inplace=True)
        self.norm = nn.LayerNorm(in_channels)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, ml_token=None):
        if ml_token is not None:
            nodes = torch.cat([ml_token, x], dim=1)
        else:
            nodes = x

        B, N, C = nodes.size()
        queries = self.hyperedge_queries.expand(B, -1, -1)
        H_attn = torch.bmm(nodes, queries.transpose(1, 2)) / (C ** 0.5)
        H_attn = torch.clamp(H_attn, min=-50.0, max=50.0)

        H_node_to_edge = F.softmax(H_attn, dim=1)
        hyperedges = torch.bmm(H_node_to_edge.transpose(1, 2), self.node_proj(nodes))
        hyperedges = self.act(hyperedges)
        hyperedges = self.dropout(hyperedges)

        H_edge_to_node = F.softmax(H_attn, dim=2)
        out = torch.bmm(H_edge_to_node, self.edge_proj(hyperedges))
        out = self.norm(out + nodes)

        if ml_token is not None:
            return out[:, 1:, :], out[:, 0, :]
        return out

class GenomicBackbone(nn.Module):
    def __init__(self, options, flags, in_channels=1, base_dim=32, num_traits=1, num_hyperedges=16):
        super().__init__()
        self.flags = flags

        self.stem = ConvNormAct1D(in_channels, base_dim, k=options['patch_size'], s=options['patch_stride'], p=options['patch_size']//2)

        self.gpe = GenomicPositionalEncoding(base_dim)

        self.layer1 = ELANBlock1D(base_dim, base_dim * 2)
        self.local_hg1 = LocalHypergraph(base_dim * 2, window_size=options['local_window_sizes'][0])
        self.pool1 = nn.MaxPool1d(2)

        self.layer2 = ELANBlock1D(base_dim * 2, base_dim * 4)
        self.local_hg2 = LocalHypergraph(base_dim * 4, window_size=options['local_window_sizes'][1])
        self.pool2 = nn.MaxPool1d(2)

        self.layer3 = ELANBlock1D(base_dim * 4, base_dim * 8)
        self.global_hg = GlobalHypergraph(base_dim * 8, num_hyperedges=num_hyperedges)

        self.ml_adapter = nn.Sequential(
            nn.Linear(num_traits * 2, base_dim * 4),
            nn.SiLU(inplace=True),
            nn.Linear(base_dim * 4, base_dim * 8)
        )


        self.fusion2 = AdaptiveFPNFusion1D(base_dim * 12, base_dim * 4)
        self.fusion1 = AdaptiveFPNFusion1D(base_dim * 6, base_dim * 2)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, ridge_pred, xgb_pred):
        ml_feats = torch.cat([ridge_pred, xgb_pred], dim=-1)
        ml_token = self.ml_adapter(ml_feats).unsqueeze(1) if self.flags[0] else None


        s0 = self.gpe(self.stem(x))

        s1 = self.layer1(s0)
        s1_hg = self.local_hg1(s1) if self.flags[1] else s1

        s2 = self.layer2(self.pool1(s1_hg))
        s2_hg = self.local_hg2(s2) if self.flags[1] else s2

        s3 = self.layer3(self.pool2(s2_hg))
        s3_trans = s3.transpose(1, 2)

        if self.flags[2] and ml_token is not None:
            s3_hg, updated_ml_token = self.global_hg(s3_trans, ml_token)
        else:
            s3_hg = self.global_hg(s3_trans) if self.flags[2] else s3_trans
            updated_ml_token = ml_token[:, 0] if ml_token is not None else torch.zeros_like(s3_trans[:, 0])
        s3_hg = s3_hg.transpose(1, 2)


        s3_hg_up = F.interpolate(s3_hg, size=s2_hg.shape[2], mode='nearest')
        f2 = self.fusion2(s2_hg, s3_hg_up)

        f2_up = F.interpolate(f2, size=s1_hg.shape[2], mode='nearest')
        f1 = self.fusion1(s1_hg, f2_up)

        out_fpn = self.global_pool(f1).squeeze(-1)
        out_ml = updated_ml_token
        return torch.cat([out_fpn, out_ml], dim=-1)




class ResidualExpert(nn.Module):
    def __init__(self, input_dim, expert_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, expert_dim),
            nn.LayerNorm(expert_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(expert_dim, expert_dim),
            nn.LayerNorm(expert_dim)
        )
        self.shortcut = nn.Linear(input_dim, expert_dim) if input_dim != expert_dim else nn.Identity()

    def forward(self, x):
        return F.silu(self.net(x) + self.shortcut(x))

class PleiotropyMMoE(nn.Module):
    def __init__(self, input_dim, expert_dim, num_experts, num_traits):
        super().__init__()
        self.experts = nn.ModuleList([ResidualExpert(input_dim, expert_dim) for _ in range(num_experts)])
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, num_experts), nn.Softmax(dim=-1)) for _ in range(num_traits)
        ])
        self.towers = nn.ModuleList([
            nn.Sequential(nn.Linear(expert_dim, 32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 1)) for _ in range(num_traits)
        ])

    def forward(self, x):
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        preds = []
        for i, gate in enumerate(self.gates):
            gate_weights = gate(x).unsqueeze(-1)
            trait_feat = torch.sum(expert_outputs * gate_weights, dim=1)
            pred = self.towers[i](trait_feat).squeeze(-1)
            preds.append(pred)
        return torch.stack(preds, dim=1)

class LoGEP(nn.Module):
    def __init__(self, num_traits, num_hyperedges, options, flags):
        super().__init__()
        self.flags = flags
        self.gate_temperature = options["gate_temperature"]
        self.fpn_branch = GenomicBackbone(
            options, flags,
            in_channels=1,
            base_dim=options['cnn_base_dim'],
            num_traits=num_traits,
            num_hyperedges=num_hyperedges
        )

        fusion_dim = options['cnn_base_dim'] * 2 + options['cnn_base_dim'] * 8
        self.mmoe = PleiotropyMMoE(
            input_dim=fusion_dim,
            expert_dim=options['expert_dim'],
            num_experts=options['num_experts'],
            num_traits=num_traits
        )
        self.global_ensemble_weights = nn.Parameter(torch.zeros(num_traits, 3))

    def forward(self, x, ridge_pred, xgb_pred):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feat = self.fpn_branch(x, ridge_pred, xgb_pred)
        deep_pred = self.mmoe(feat)

        weights = F.softmax(self.global_ensemble_weights / self.gate_temperature, dim=-1)
        w_ridge = weights[:, 0].unsqueeze(0).expand(x.size(0), -1)
        w_xgb   = weights[:, 1].unsqueeze(0).expand(x.size(0), -1)
        w_deep  = weights[:, 2].unsqueeze(0).expand(x.size(0), -1)

        final_pred = (w_ridge * ridge_pred) + (w_xgb * xgb_pred) + (w_deep * deep_pred)
        return (final_pred if self.flags[3] else deep_pred), deep_pred, weights, feat
