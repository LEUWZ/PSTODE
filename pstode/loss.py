"""
@author: liuwz
@email: liuwz03@163.com
@file: loss.py
"""

import math
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# 从 (a,b,c) 构造下三角 L 和 log|Σ|
# Σ = L L^T，L = [[s_x, 0], [c, s_y]], s_x=softplus(a)+eps, s_y=softplus(b)+eps
# -----------------------------
def build_scale_tril_from_abc(
    raw_abc: torch.Tensor,
    *,
    min_scale: float = 1e-3,
    clamp_c: float | None = None,
):
    """
    raw_abc: [Nv, K, H, 3] -> (a, b, c)
    返回:
        L:      [Nv, K, H, 2, 2]
        logdet: [Nv, K, H]  (= 2*(log s_x + log s_y))
    """
    a = raw_abc[..., 0]
    b = raw_abc[..., 1]
    c = raw_abc[..., 2]
    if clamp_c is not None:
        c = torch.clamp(c, -clamp_c, clamp_c)

    # 对角正数
    sx = F.softplus(a) + min_scale
    sy = F.softplus(b) + min_scale

    # 组装下三角
    L = torch.zeros(
        (*raw_abc.shape[:-1], 2, 2), dtype=raw_abc.dtype, device=raw_abc.device
    )
    L[..., 0, 0] = sx
    L[..., 1, 0] = c
    L[..., 1, 1] = sy

    logdet = 2.0 * (torch.log(sx) + torch.log(sy))  # log|Σ|
    return L, logdet


# -----------------------------
# Cholesky 版多模态 NLL（掩码 + logits 聚合 + 按步平均）
# -----------------------------
def nll_traj_cholesky(
    pred: torch.Tensor,  # [Nv, K, H, 2]
    chol_params: torch.Tensor,  # [Nv, K, H, 3] -> raw (a,b,c)
    gt: torch.Tensor,  # [Nv, H, 2]
    mask: torch.Tensor,  # [Nv, H]  1/True 有效
    mode_logits: torch.Tensor,  # [Nv, K]
    *,
    min_scale: float = 1e-3,
    clamp_c: float | None = None,
    reduction: str = "mean",  # "mean" | "sum" | "none"
    average_per_step: bool = True,
):
    Nv, K, H, _ = pred.shape
    assert chol_params.shape == (Nv, K, H, 3)
    assert gt.shape == (Nv, H, 2)
    assert mask.shape == (Nv, H)
    assert mode_logits is not None and mode_logits.shape == (Nv, K)

    # 构造 L 与 log|Σ|
    L, logdet = build_scale_tril_from_abc(
        chol_params, min_scale=min_scale, clamp_c=clamp_c
    )  # [Nv,K,H,2,2], [Nv,K,H]

    # 误差
    diff = gt[:, None, :, :] - pred  # [Nv,K,H,2]

    # 解 z = L^{-1} diff（下三角求解）
    B = Nv * K * H
    L_flat = L.reshape(B, 2, 2)
    diff_flat = diff.reshape(B, 2, 1)
    z = torch.linalg.solve_triangular(L_flat, diff_flat, upper=False)  # [B,2,1]
    z = z.reshape(Nv, K, H, 2)

    quad = (z**2).sum(dim=-1)  # [Nv,K,H]
    log2pi = math.log(2 * math.pi)
    per_step_logp = -0.5 * (quad + logdet + 2.0 * log2pi)  # [Nv,K,H]

    # 掩码 + 时间聚合
    m = mask.to(per_step_logp.dtype)  # [Nv,H]
    per_step_logp = per_step_logp * m[:, None, :]  # [Nv,K,H]
    valid_counts = m.sum(-1).clamp(min=1.0)  # [Nv]
    if average_per_step:
        logp_per_mode = per_step_logp.sum(-1) / valid_counts[:, None]  # [Nv,K]
    else:
        logp_per_mode = per_step_logp.sum(-1)  # [Nv,K]

    # MoG 聚合（logits + logp -> logsumexp）
    joint = mode_logits + logp_per_mode
    nll = -torch.logsumexp(joint, dim=1)  # [Nv]

    # 归约
    if reduction == "mean":
        loss = nll.mean()
    elif reduction == "sum":
        loss = nll.sum()
    elif reduction == "none":
        loss = nll
    else:
        raise ValueError("reduction must be 'mean'|'sum'|'none'")

    return loss


# ============= 加权MSE损失 =============
def loss_wMSE(
    pred_trajectories: torch.Tensor,
    gt_trajectory: torch.Tensor,
    confidences: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    assert (
        len(pred_trajectories.shape) == 4
    ), "Predicted trajectories must have 4 dimensions"

    # expand mask
    expanded_mask = mask.unsqueeze(1)  # [batch_size, 1, seq_len]

    # calculate the MSE between each mode and the ground truth trajectory, only considering valid trajectory points
    # --> [batch_size, num_modes, seq_len]
    squared_error = (
        torch.norm(pred_trajectories - gt_trajectory.unsqueeze(1), dim=-1) ** 2
    )
    # --> [batch_size, num_modes, seq_len]
    masked_error = squared_error * expanded_mask

    # normalize by the number of valid points for each sequence
    # --> [batch_size, 1]
    valid_points = mask.sum(dim=-1, keepdim=True)
    # --> [batch_size, num_modes]
    mse_per_mode = torch.sum(masked_error, dim=-1) / (valid_points + 1e-6)

    # use confidence weighted loss
    weighted_loss = mse_per_mode * confidences

    return weighted_loss.sum(dim=-1).mean()


# ============= 最优MSE =============
def loss_bestMSE(
    pred_trajectories: torch.Tensor,
    gt_trajectory: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    assert (
        len(pred_trajectories.shape) == 4
    ), "Predicted trajectories must have 4 dimensions"

    batch_size, num_modes, seq_len, _ = pred_trajectories.shape

    # expand mask
    expanded_mask = mask.unsqueeze(1)  # [batch_size, 1, seq_len]

    # calculate the MSE between each mode and the ground truth trajectory, only considering valid trajectory points
    # --> [batch_size, num_modes, seq_len]
    squared_error = (
        torch.norm(pred_trajectories - gt_trajectory.unsqueeze(1), dim=-1) ** 2
    )
    # --> [batch_size, num_modes, seq_len]
    masked_error = squared_error * expanded_mask

    # normalize by the number of valid points for each sequence
    # --> [batch_size, 1]
    valid_points = mask.sum(dim=-1, keepdim=True)
    # --> [batch_size, num_modes]
    mse_per_mode = torch.sum(masked_error, dim=-1) / (valid_points + 1e-6)

    # get the minimum MSE across modes
    # --> [batch_size]
    min_mse, _ = torch.min(mse_per_mode, dim=-1)

    return min_mse.mean()


# ============= 多样性损失 =============
def loss_diversity(preds_xy, mask_agent, margin=2.0):
    # 平均成对距离的 hinge，促使模态分开一点点
    Nv, K, T, _ = preds_xy.shape
    if K < 2:
        return preds_xy.new_tensor(0.0)
    valid = mask_agent > 0.5
    preds_v = preds_xy[valid]  # [Nv',K,T,2]
    acc = preds_v.new_tensor(0.0)
    pairs = 0
    for i in range(K):
        for j in range(i + 1, K):
            d = torch.norm(preds_v[:, i] - preds_v[:, j], dim=-1).mean(dim=-1)  # [Nv']
            acc += F.relu(margin - d).mean()
            pairs += 1
    return acc / max(1, pairs)


# ========================= 总损失函数 =========================
def loss_func(
    pred_xy: torch.Tensor,
    pred_params: torch.Tensor,
    gt_xy: torch.Tensor,
    mode_logits: torch.Tensor,
    mask_time: torch.Tensor,
    mask_agent: torch.Tensor,
):
    """
    Calculate the total loss
    """

    mode_prob = (
        F.softmax(mode_logits, dim=-1)
        if mode_logits is not None
        else torch.ones(pred_xy.size(0), pred_xy.size(1)).to(pred_xy.device)
        / pred_xy.size(1)
    )

    mask = mask_time * mask_agent.unsqueeze(-1)  # [Nv, H]
    mse_loss = loss_bestMSE(pred_xy, gt_xy, mask)

    if pred_xy.size(1) == 1:
        return mse_loss, {
            "loss": mse_loss,
        }

    mask_agent = mask[:, 0]
    diversity_loss = loss_diversity(pred_xy, mask_agent)

    # 置信度加权的准确率损失
    weight_loss = loss_wMSE(pred_xy, gt_xy, mode_prob, mask)

    # Cholesky 版 NLL
    nll_loss = nll_traj_cholesky(
        pred=pred_xy,
        chol_params=pred_params,
        gt=gt_xy,
        mask=mask,
        mode_logits=mode_logits,
        min_scale=1e-3,
        clamp_c=None,  # 早期可以设 5.0 稳一稳
        reduction="mean",
        average_per_step=True,
    )

    loss = diversity_loss * 0.01 + weight_loss  * 0.3 + nll_loss
    
    if loss.isnan():
        raise ValueError("Loss is NaN. Check the inputs and model outputs.")

    return loss, {
        "loss": loss,
        "mse_loss": mse_loss.item(),
        "diversity_loss": diversity_loss.item(),
        "nll_loss": nll_loss.item(),
        "weight_loss": weight_loss.item(),
    }
