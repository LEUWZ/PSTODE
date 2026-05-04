# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: experiment.py
@desc: TODO: 
"""
import argparse

import torch
from torch import nn
from torch_geometric.data import HeteroData

from base import LitBaseModule

from datafactory.dataset import CustomDataset
from datafactory.dataset import HIGHD_NORMAL_VALUES, EXID_NORMAL_VALUES

from pstode.loss import loss_func


class PSTODEDataset(CustomDataset):

    def __init__(self, args, stage: str):
        super().__init__(args, stage)


class Experiment(LitBaseModule):

    def __init__(self, model: nn.Module, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.model = model

    def forward(self, data: HeteroData):
        mask_time = data["agent"].mask_y  # [N, T_out]
        mask_agent = data["agent"].mask_target  # [N,]
        gt_xy = data["agent"].y[..., :2]  # [N, T_out, 2]

        torch.cuda.reset_peak_memory_stats()
        pred_xy, mode_logits, pred_params = self.model(data)
        peak_memory = torch.cuda.max_memory_allocated()

        # Compute the loss
        loss, loss_dict = loss_func(
            pred_xy=pred_xy,
            pred_params=pred_params,
            gt_xy=gt_xy,
            mode_logits=mode_logits,
            mask_time=mask_time,
            mask_agent=mask_agent,
        )

        if torch.isnan(loss):
            raise ValueError("Loss is NaN. Check model outputs and loss computation.")

        pred_prob = torch.softmax(mode_logits, dim=1)  # [N, K]

        return loss, pred_xy, gt_xy, pred_prob


class PSTODEDatasetNormal(CustomDataset):

    def __init__(self, args, stage: str):
        super().__init__(args, stage)

        if args.dataset == "highd":
            self._normal_values = HIGHD_NORMAL_VALUES
        elif args.dataset == "exid":
            self._normal_values = EXID_NORMAL_VALUES


from models.baseline.resnet.model import TrajResNet


class ExperimentNormal(LitBaseModule):

    def __init__(self, model: nn.Module, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.model = model
        self.res_model = TrajResNet(
            in_feat=7 * 15,
            hidden_dim=128,
            num_modes=args.K,
            pred_horizon=25,
            num_blocks=1,
        )

        if args.dataset == "highd":
            self._normal_values = HIGHD_NORMAL_VALUES
        elif args.dataset == "exid":
            self._normal_values = EXID_NORMAL_VALUES

    def forward(self, data: HeteroData):
        mask_time = data["agent"].mask_y  # [N, T_out]
        mask_agent = data["agent"].mask_target  # [N,]
        gt_xy = data["agent"].y[..., :2]  # [N, T_out, 2]

        pred_xy, mode_logits, pred_params = self.model(data)
        pred_xy = self.res_model(data) + pred_xy  # 残差连接

        # Compute the loss
        loss, loss_dict = loss_func(
            pred_xy=pred_xy,
            pred_params=pred_params,
            gt_xy=gt_xy,
            mode_logits=mode_logits,
            mask_time=mask_time,
            mask_agent=mask_agent,
        )

        if torch.isnan(loss):
            raise ValueError("Loss is NaN. Check model outputs and loss computation.")

        pred_prob = torch.softmax(mode_logits, dim=1)  # [N, K]

        return loss, pred_xy, gt_xy, pred_prob
