# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: base.py
"""
import lightning.pytorch as pl
import torch
from torch import nn, Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import HeteroData

from typing import Dict, Any
import argparse

from datafactory.dataset import renorm_data


def masked_mean(x, m, dim=None, keepdim=False, eps=1e-8):
    if m is None:
        return x.mean(dim=dim, keepdim=keepdim)
    w = m.float()
    if dim is None:
        return (x * w).sum() / (w.sum().clamp_min(eps))
    return (x * w).sum(dim=dim, keepdim=keepdim) / (
        w.sum(dim=dim, keepdim=keepdim).clamp_min(eps)
    )


def minADE_FDE_from_preds(preds_xy, gt_xy, mask_time, mask_agent, normal_values=None):
    """
    preds_xy:[Nv,K,T,2], gt_xy:[Nv,T,2], mask_time:[Nv,T], mask_agent:[Nv]
    返回: (minADE, minFDE, ade_node_k:[Nv,K])
    """
    if normal_values is not None:
        preds_xy = renorm_data(preds_xy, normal_values[:2])
        gt_xy = renorm_data(gt_xy, normal_values[:2])

    Nv, K, T, _ = preds_xy.shape
    mt = mask_time.float()
    ma = mask_agent.float()

    diff = preds_xy - gt_xy.unsqueeze(1)  # [Nv,K,T,2]
    dist = torch.norm(diff, dim=-1)  # [Nv,K,T]
    denom = mt.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # [Nv,1]
    ade_node_k = (dist * mt.unsqueeze(1)).sum(-1) / denom  # [Nv,K]
    minADE = masked_mean(ade_node_k.min(dim=1).values, ma)
    maxADE = masked_mean(ade_node_k.max(dim=1).values, ma)

    # FDE：按每个 agent 的最后有效时刻
    last_idx = mt.long().sum(dim=-1).clamp_min(1) - 1  # [Nv]
    gather_idx = last_idx.view(Nv, 1, 1).expand(-1, K, 1)  # [Nv,K,1]
    end_err = torch.gather(dist, dim=2, index=gather_idx).squeeze(-1)  # [Nv,K]
    minFDE = masked_mean(end_err.min(dim=1).values, ma)
    maxFDE = masked_mean(end_err.max(dim=1).values, ma)
    return minADE, minFDE, maxADE, maxFDE, ade_node_k


class LitBaseModule(pl.LightningModule):
    """Lightning Module for training models on dataset.

    This my provides basic training functionality including:
    - Data preparation
    - Forward pass
    - Training, validation and test steps
    - Optimizer and learning rate scheduler configuration

    Attributes:
        model: Neural network design
        max_epochs: Maximum number of training epochs
        lr: Learning rate for optimization
    """

    def __init__(self, args: argparse.Namespace) -> None:
        """Initialize the my.

        Args:
            model: Neural network design to train
            config_path: Path to configuration file
        """
        super().__init__()

        self.lr = args.lr
        self._normal_values = None

    def forward(self, data: HeteroData) -> tuple[Any, Any, Any, Any]:
        """Forward pass of the design."""
        return None, None, None, None

    def training_step(self, data: HeteroData) -> Tensor:
        """Training step."""
        loss, pred_traj, gt, logits = self.forward(data)

        gt_xy = data["agent"].y[..., :2]  # [Nv,T,2]
        mask_t = data["agent"].mask_y  # [Nv,T]
        mask_a = data["agent"].mask_target  # [Nv]
        preds_xy = pred_traj[..., :2]  # [Nv,K,T,2]

        minADE, minFDE, maxADE, maxFDE, ade_node_k = minADE_FDE_from_preds(
            preds_xy, gt_xy, mask_t, mask_a, self._normal_values
        )

        # Record all losses
        record_dict = {
            "train_loss": loss,
            "train_mADE": minADE,
            "train_mFDE": minFDE,
            "train_xADE": maxADE,
            "train_xFDE": maxFDE,
        }

        self.log_dict(
            record_dict,
            on_step=True,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            batch_size=gt.size(0),
        )

        return loss

    def validation_step(self, data: HeteroData) -> None:
        """Validation step."""
        loss, pred_traj, gt, logits = self.forward(data)

        gt_xy = data["agent"].y[..., :2]  # [Nv,T,2]
        mask_t = data["agent"].mask_y  # [Nv,T]
        mask_a = data["agent"].mask_target  # [Nv]
        preds_xy = pred_traj[..., :2]  # [Nv,K,T,2]

        minADE, minFDE, maxADE, maxFDE, ade_node_k = minADE_FDE_from_preds(
            preds_xy, gt_xy, mask_t, mask_a, self._normal_values
        )

        record_dict = {
            "valid_loss": loss,
            "valid_mADE": minADE,
            "valid_mFDE": minFDE,
            "valid_xADE": maxADE,
            "valid_xFDE": maxFDE,
            "lr": self.optimizers().param_groups[0]["lr"],
        }

        self.log_dict(
            record_dict,
            on_step=False,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            batch_size=gt.size(0),
        )

    def test_step(self, data: HeteroData) -> Any:
        pass

    def predict_step(self, data: HeteroData) -> Dict[str, Tensor]:
        """Prediction step with denormalization."""
        _, pred_traj, gt, logits = self.forward(data)

        file_path = data["agent"].file_path  # [N,]
        batch = data["agent"].batch  # [N,]
        preds_xy = pred_traj[..., :2]  # [N,K,T,2]
        gt_xy = data["agent"].y[..., :2]  # [N,T,2]
        pi = logits.softmax(dim=-1) if logits is not None else None  # [N,K]

        mask_t = data["agent"].mask_y  # [N,T]
        mask_a = data["agent"].mask_target  # [N,]

        if self._normal_values is not None:
            preds_xy = renorm_data(preds_xy, self._normal_values[:2])
            gt_xy = renorm_data(gt_xy, self._normal_values[:2])

        return {
            "file_path": file_path,  # [N,]
            "batch": batch,  # [N,]
            "y_hat": preds_xy,  # [N,K,T,2]
            "y": gt_xy,  # [N,T,2]
            "p": pi,  # [N,K]
            "mask_y": mask_t,  # [N,T]
            "mask_target": mask_a,  # [N,]
        }

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers.

        Returns:
            Dictionary containing optimizer and scheduler configurations
        """
        optimizer = AdamW(self.parameters(), lr=self.lr, weight_decay=0.01)

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=10,
            min_lr=1e-6,
            # threshold=0.001,
            threshold_mode="abs",
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "valid_loss",
                "frequency": 1,
            },
        }

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Called when saving a checkpoint.

        Args:
            checkpoint: Checkpoint dictionary
        """
        checkpoint["model_state"] = self.model.state_dict()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Called when loading a checkpoint.

        Args:
            checkpoint: Checkpoint dictionary
        """
        self.model.load_state_dict(checkpoint["model_state"])
