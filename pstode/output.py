# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: output.py
"""

import math
import torch
import torch.nn as nn


# -----------------------------
# 时间位置编码（正余弦，固定）
# -----------------------------
class SinTimeEmbed(nn.Module):
    """
    生成固定的正余弦时间嵌入 [H, d_time]
    """

    def __init__(self, H: int, d_time: int = 32, max_period: float = 10_000.0):
        super().__init__()
        pe = torch.zeros(H, d_time)
        pos = torch.arange(H, dtype=torch.float32).unsqueeze(1)  # [H,1]
        div = torch.exp(
            torch.arange(0, d_time, 2).float() * (-math.log(max_period) / d_time)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self) -> torch.Tensor:
        return self.pe  # [H, d_time]


# -----------------------------
# 轨迹上下文（位置/速度/加速度） + 时间嵌入 + 模态特征 z
# 输出 Cholesky 原始参数 (a, b, c)
# -----------------------------
class CholeskyHead_TimeTraj(nn.Module):
    """
    输入:
        z:    [Nv, K, dim]      模态级别特征（来自你上游的编码器/ODE隐变量）
        pred: [Nv, K, H, 2]     已生成的轨迹（用于提取几何上下文特征）
    输出:
        raw_abc: [Nv, K, H, 3]  其中 a,b 通过 softplus -> 对角尺度 s_x,s_y；c 为下三角偏项
    """

    def __init__(
        self,
        dim: int,
        H: int,
        hidden: int = 128,
        d_time: int = 32,
        traj_feat_dim: int = 32,
        init_logvar: float = 0.0,
    ):
        super().__init__()
        self.H = H
        self.tok = SinTimeEmbed(H, d_time)

        # 轨迹派生特征：位置(2) + 速度(2) + 加速度(2) => 6 维 -> 投影到 traj_feat_dim
        self.traj_proj = nn.Linear(6, traj_feat_dim)

        in_dim = dim + d_time + traj_feat_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
        )
        # 让 a,b 初值对应 logσ~init_logvar；c 初值为 0
        with torch.no_grad():
            nn.init.zeros_(self.mlp[-1].weight)
            b = self.mlp[-1].bias
            b[0] = init_logvar
            b[1] = init_logvar
            b[2] = 0.0

    @staticmethod
    def _traj_feats(pred: torch.Tensor) -> torch.Tensor:
        """
        pred: [Nv, K, H, 2] -> features: [Nv, K, H, 6]
        (x,y, vx,vy, ax,ay)
        """
        pos = pred
        vel = torch.diff(pred, dim=2, prepend=pred[:, :, 0:1, :])
        acc = torch.diff(vel, dim=2, prepend=vel[:, :, 0:1, :])
        feats = torch.cat([pos, vel, acc], dim=-1)
        return feats

    def forward(self, z: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        Nv, K, dim = z.shape
        H = self.H
        device = z.device
        dtype = z.dtype

        t = self.tok().to(device=device, dtype=dtype)  # [H, d_time]
        z_exp = z[:, :, None, :].expand(Nv, K, H, dim)  # [Nv,K,H,dim]
        t_exp = t[None, None, :, :].expand(Nv, K, H, -1)  # [Nv,K,H,d_time]

        traj_f = self._traj_feats(pred)  # [Nv,K,H,6]
        traj_f = self.traj_proj(traj_f)  # [Nv,K,H,traj_feat_dim]

        x = torch.cat(
            [z_exp, t_exp, traj_f], dim=-1
        )  # [Nv,K,H,(dim+d_time+traj_feat_dim)]
        raw_abc = self.mlp(x)  # [Nv,K,H,3] -> (a,b,c)
        return raw_abc


# -----------------------------
# 模态权重头：z -> 每个模态 1 个 logit
# -----------------------------
class ModeLogitsHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [Nv, K, dim] -> logits: [Nv, K]
        """
        return self.mlp(z).squeeze(-1)


# -----------------------------
# 整合
# -----------------------------
class OutputModule(nn.Module):
    def __init__(
        self,
        z_dim: int,
        H: int,
        cholesky_hidden: int = 128,
        mode_logits_hidden: int = 128,
        d_time: int = 64,
        traj_feat_dim: int = 64,
        init_logvar: float = 0.0,
    ):
        super().__init__()
        self.cholesky_head = CholeskyHead_TimeTraj(
            dim=z_dim,
            H=H,
            hidden=cholesky_hidden,
            d_time=d_time,
            traj_feat_dim=traj_feat_dim,
            init_logvar=init_logvar,
        )
        self.mode_logits_head = ModeLogitsHead(
            dim=z_dim,
            hidden=mode_logits_hidden,
        )

    def forward(
        self, z: torch.Tensor, pred: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        输入:
            z:    [Nv, K, dim]      模态级别特征（来自你上游的编码器/ODE隐变量）
            pred: [Nv, K, H, 2]     已生成的轨迹（用于提取几何上下文特征）
        输出:
            raw_abc:     [Nv, K, H, 3]  其中 a,b 通过 softplus -> 对角尺度 s_x,s_y；c 为下三角偏项
            mode_logits: [Nv, K]       每个模态的 logit（用于计算模态权重）
        """
        raw_abc = self.cholesky_head(z, pred)  # [Nv,K,H,3]
        mode_logits = self.mode_logits_head(z)  # [Nv,K]
        return raw_abc, mode_logits
