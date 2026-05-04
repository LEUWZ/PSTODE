# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: model.py
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ResGatedGraphConv

from torchdiffeq import odeint

from pstode.knode import BicycleNODEFunc
from pstode.output import OutputModule
from pstode.config import Config


class PositionalEncoding(nn.Module):
    """Temporal positional encoder"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, start_idx: int = 0) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch_size, seq_len, feature_dim]
            start_idx: Start index for positional encoding
        """
        return x + self.pe[start_idx : start_idx + x.size(1)]


class TemporalEncoder(nn.Module):
    """Enhanced temporal feature encoder using LSTM to capture long-term dependencies"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = True,
    ):
        super().__init__()

        # Embedding
        self.embed = nn.Linear(input_dim, hidden_dim)
        self.pos_enc = PositionalEncoding(hidden_dim)

        # Bidirectional LSTM layer
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        k = 2 if bidirectional else 1

        # Hidden state processing
        self.fc = nn.Linear(hidden_dim // 2 * k, hidden_dim)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.kaiming_normal_(
                            param.data, mode="fan_in", nonlinearity="relu"
                        )

    def forward(
        self,
        x: torch.Tensor,  # [batch, seq_len, input_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape

        # 1. Position encoding
        # --> [batch, seq_len, hidden_dim]
        x_embed = self.embed(x)
        x_embed = self.pos_enc(x_embed)
        x_embed = F.gelu(x_embed)

        # 2. LSTM processing
        # --> out: [batch, seq_len, hidden_dim // 2 * k]
        # --> h_n: [num_layers * k, batch, hidden_dim // 2]
        out, (h_n, _) = self.rnn(x_embed)
        # out, h_n = self.rnn(x_embed)

        # return out, hidden_feats.squeeze(-1)
        out = self.fc(out)
        h_n = h_n.permute(1, 0, 2).reshape(batch_size, -1)
        return out, h_n


class SpatialInteractionEncoder(nn.Module):
    """Spatial interaction encoder using graph attention networks to design entity relationships"""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Vehicle size embedding
        self.size_embed = nn.Linear(2 + hidden_dim, hidden_dim)

        self.agent_inter = ResGatedGraphConv(
            in_channels=hidden_dim, out_channels=hidden_dim
        )

        # Final feature fusion
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, ResGatedGraphConv):
                for name, param in m.named_parameters():
                    if "lin" in name and "weight" in name:
                        nn.init.kaiming_normal_(
                            param.data, mode="fan_in", nonlinearity="relu"
                        )

    def forward(
        self,
        agent_feats: torch.Tensor,  # [batch, hidden_dim]
        agent2agent: torch.Tensor,  # [batch, 2] agent-agent connection
        agent_size: torch.Tensor,  # [batch, 2] vehicle size
    ) -> torch.Tensor:
        # Encode vehicle size
        # --> [batch, hidden_dim]
        concat_feats = torch.cat([agent_feats, agent_size], dim=-1)
        size_feats = self.size_embed(concat_feats)
        size_feats = F.gelu(size_feats)

        # Agent-agent interaction
        # --> [batch, hidden_dim]
        inter_feats = self.agent_inter(size_feats, agent2agent)

        # Feature fusion
        # --> [batch, hidden_dim]
        combined_feats = torch.cat([agent_feats, inter_feats], dim=-1)
        fused_feats = self.fusion(combined_feats)

        return self.dropout(fused_feats)


class AttentiveGatedFusion(nn.Module):
    """Attention-enhanced spatio-temporal fusion"""

    def __init__(
        self,
        hidden_dim: int,
        fusion_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Multi-head self-attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.self_norm = nn.LayerNorm(hidden_dim)

        # Cross-modal attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)

        # Fusion gate
        self.fusion_gate = nn.Linear(hidden_dim, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.fusion_proj = nn.Linear(hidden_dim, fusion_dim)

        self.init_weights()

    def init_weights(self):
        """
        Initialize weights
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.kaiming_normal_(
                    m.in_proj_weight, mode="fan_in", nonlinearity="relu"
                )

    def forward(
        self,
        temporal_feats: torch.Tensor,  # [batch, seq_len, hidden_dim]
        spatial_feats: torch.Tensor,  # [batch, hidden_dim]
    ) -> torch.Tensor:
        # Temporal feature self-attention
        # --> [batch, seq_len, hidden_dim]
        temp_attn, _ = self.self_attn(temporal_feats, temporal_feats, temporal_feats)
        temp_attn = self.self_norm(temporal_feats + self.dropout(temp_attn))
        # --> [batch, hidden_dim]
        temp_attn = F.gelu(temp_attn[:, -1])

        # Cross-modal attention
        # --> [batch, hidden_dim]
        cross_attn, _ = self.cross_attn(spatial_feats, temp_attn, temp_attn)
        cross_attn = self.cross_norm(spatial_feats + self.dropout(cross_attn))
        cross_attn = F.gelu(cross_attn)

        # 4. Adaptive fusion
        # --> [batch, hidden_dim]
        concat_feat = temp_attn * cross_attn
        fusion_gate = self.fusion_gate(concat_feat)
        fusion_gate = self.fusion_norm(fusion_gate)
        fusion_gate = F.sigmoid(fusion_gate)

        fused = fusion_gate * temp_attn + (1 - fusion_gate) * cross_attn

        return F.leaky_relu(self.fusion_proj(fused))


class SpatioTemporalEncoder(nn.Module):
    """Enhanced spatio-temporal encoder"""

    def __init__(
        self,
        input_dim,
        num_modes,
        hidden_dims,
        num_layers,
        dropout,
        bidirectional,
        num_heads,
        fusion_dim,
    ):
        super().__init__()

        input_dim = input_dim
        self.num_modes = num_modes

        assert (
            len(hidden_dims) == len(num_layers) == self.num_modes
        ), "Inconsistent hidden dimensions: {}, num_layers: {}, num_modes: {}".format(
            hidden_dims, num_layers, self.num_modes
        )

        # Temporal feature encoder
        self.t_encoder = nn.ModuleList(
            [
                TemporalEncoder(
                    input_dim=input_dim,
                    hidden_dim=hidden_dims[i],
                    num_layers=num_layers[i],
                    dropout=dropout,
                    bidirectional=bidirectional,
                )
                for i in range(self.num_modes)
            ]
        )

        # Spatial interaction encoder
        self.s_encoder = nn.ModuleList(
            [
                SpatialInteractionEncoder(
                    hidden_dim=hidden_dims[i],
                    dropout=dropout,
                )
                for i in range(self.num_modes)
            ]
        )

        # Gated fusion
        self.g_fusion = nn.ModuleList(
            [
                AttentiveGatedFusion(
                    hidden_dim=hidden_dims[i],
                    fusion_dim=fusion_dim,
                    num_heads=num_heads[i],
                    dropout=dropout,
                )
                for i in range(self.num_modes)
            ]
        )

    def forward(
        self,
        agent_traj: torch.Tensor,  # [batch, seq_len, 9]
        agent_feat: torch.Tensor,  # [batch, 2]
        agent2agent: torch.Tensor,  # [batch, 2]
    ):
        temp_feats = []
        fusion_feats = []
        for i in range(self.num_modes):
            # Temporal feature encoding
            # --> [batch, seq_len, hidden_dim], [batch, hidden_dim]
            temp_feat, temp_hidden = self.t_encoder[i](agent_traj)

            # Spatial feature encoding
            # --> [batch, hidden_dim]
            spat_feat = self.s_encoder[i](
                temp_hidden,
                agent2agent,
                agent_feat,  # vehicle size information
            )

            # Spatio-temporal feature fusion
            # --> [batch, hidden_dim]
            fusion_feat = self.g_fusion[i](temp_feat, spat_feat)

            temp_feats.append(temp_feat)
            fusion_feats.append(fusion_feat)

        return temp_feats, fusion_feats


class PSTODE(nn.Module):
    """Enhanced Multi-mode ODE Trajectory Prediction Model"""

    def __init__(self, args: argparse.Namespace):
        super().__init__()

        self.num_modes = args.K
        if args.dataset == "highd":
            self.alpha_x = 0.8 # 1.0
            self.alpha_y = 0.8 # 1.0
            self.tau_steer = 0.1
        elif args.dataset == "exid":
            self.alpha_x = 0.8 # 0.1
            self.alpha_y = 0.8 # 0.1
            self.tau_steer = 0.1 # 0.01
        else:
            raise ValueError(f"Unsupported dataset: {args.dataset}")

        config = Config(num_modes=self.num_modes)

        dt = config.dt
        frame_rate = config.frame_rate
        self.input_dim = config.input_dim
        output_dim = config.output_dim
        output_frame = config.output_frame

        self.ode_method = config.ode_method

        # Time step
        self.dts = torch.arange(
            0.0, output_frame / frame_rate + dt, dt, dtype=torch.float32
        )

        # Encoder
        fusion_dim = config.fusion_dim
        self.encoder = SpatioTemporalEncoder(
            input_dim=self.input_dim,
            num_modes=self.num_modes,
            hidden_dims=config.hidden_dims,
            num_layers=config.num_layers,
            dropout=config.dropout,
            bidirectional=config.bidirectional,
            num_heads=config.num_heads,
            fusion_dim=fusion_dim,
        )

        # ODE module
        self.ode_func = nn.ModuleList(
            [
                BicycleNODEFunc(
                    hidden_dim=fusion_dim,
                    alpha_x=self.alpha_x,
                    alpha_y=self.alpha_y,
                    tau_steer=self.tau_steer,
                )
                for i in range(self.num_modes)
            ]
        )

        # output
        self.decoder = OutputModule(z_dim=fusion_dim, H=output_frame)

    def forward(self, data):
        # Get input data
        state = data["agent"].x[..., : self.input_dim]
        agent_feat = data["agent"].x[:, -1, -2:]  # vehicle size [length, width]
        agent2agent = data["agent", "to", "agent"].edge_index  # [2, batch]

        device = state.device

        # Encode history trajectory
        # --> List[num_modes]: [batch, his_len, hidden_dim], [batch, hidden_dim]
        _, encoder_feats = self.encoder(
            agent_traj=state,
            agent_feat=agent_feat,
            agent2agent=agent2agent,
        )

        # ODE integration for each mode
        # --> [batch, num_modes, fut_len, 2]
        pred_xy = []
        # Initial state
        current_state = state[:, -1, :7]  # [batch, 7] x, y, vx, vy, ax, ay, psi

        for i in range(self.num_modes):
            mode_feat = encoder_feats[i]  # [batch, hidden_dim]

            _, next_state = odeint(
                self.ode_func[i],
                (mode_feat, current_state),
                self.dts.to(device),
                method=self.ode_method,
                # rtol=eval(self.ode_solver.rtol),
                # atol=eval(self.ode_solver.atol),
            )
            pred_xy.append(next_state.permute(1, 0, 2)[:, 1:, :2])

        pred_xy = torch.stack(pred_xy, dim=1)  # [batch, K, fut_len, 2]

        z = torch.stack(encoder_feats, dim=1)  # [batch, K, dim]
        pred_params, mode_logits = self.decoder.forward(z, pred_xy)

        return pred_xy, mode_logits, pred_params
