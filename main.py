# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: main.py
@desc: TODO: 包含训练、测试
"""
import gc

import logging
from typing import Optional
from pathlib import Path
from datetime import datetime
import argparse

import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.multiprocessing import set_sharing_strategy
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    Callback,
    ModelCheckpoint,
    EarlyStopping,
    TQDMProgressBar,
)
import lightning.pytorch as pl
from lightning.pytorch.strategies import Strategy, DDPStrategy
from lightning.pytorch.loggers import Logger, TensorBoardLogger
from lightning.pytorch.profilers import SimpleProfiler

from datafactory.datamodule import BaseDataModule

from pstode.model import PSTODE
from pstode.experiment import Experiment as PSTODEExperiment
from pstode.experiment import PSTODEDataset

MODELS_DICT = {
    "pstode": {"model": PSTODE, "base": PSTODEExperiment, "dataset": PSTODEDataset},
}

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Set up multiprocessing strategy
set_sharing_strategy("file_system")


class Mainer:
    SEED = 42

    def __init__(self, args: argparse.Namespace) -> None:

        self.args = args
        self.model_name = args.model_name
        self.dataset = args.dataset
        self.use_logger = args.use_logger
        self.early_stopping = args.early_stopping
        self.store_model = args.store_model
        self.patience = args.patience
        self.use_cuda = args.use_cuda
        self.dry_run = args.dry_run
        self.overwrite = args.overwrite

        # Set random seed
        seed_everything(self.SEED, workers=True)
        logger.info(f"Set random seed to {self.SEED}")

        # Set checkpoint save path
        save_dir = f"d{args.attention_distance}m{args.K}-{datetime.now().strftime('%Y%m%d%H%M%S')}"

        save_root = Path(f"{args.save_root}/{args.model_name}")
        self.save_root = save_root / self.dataset / save_dir
        self.save_root.mkdir(parents=True, exist_ok=True)
        logger.info(f"Save root: {self.save_root}")

        # Initialize model and data module
        model = MODELS_DICT[self.model_name]["model"]
        experiment_module = MODELS_DICT[self.model_name]["base"]
        dataset_module = MODELS_DICT[self.model_name][f"dataset"]

        self.exp_module = experiment_module(model=model(self.args), args=self.args)
        self.datamodule = BaseDataModule(self.args, dataset_module=dataset_module)

        # Set up logger
        self.logger: Optional[Logger] = None
        if self.use_logger:
            self.logger = TensorBoardLogger(save_dir=self.save_root, name="logs")
            logger.info("TensorBoard logger initialized")

        self._setup_callbacks()
        self._setup_strategy()

    def _setup_callbacks(self) -> None:
        """Set callbacks"""
        self.callback_list: list[Callback] = []

        dirpath = self.save_root / "checkpoints"
        dirpath.mkdir(parents=True, exist_ok=True)

        if self.store_model:
            ckpt_cb_mADE = ModelCheckpoint(
                dirpath=dirpath,
                filename="valid_mADE",
                monitor="valid_mADE",
                mode="min",
            )
            ckpt_cb_mFDE = ModelCheckpoint(
                dirpath=dirpath,
                filename="valid_mFDE",
                monitor="valid_mFDE",
                mode="min",
            )

            ckpt_epoch = ModelCheckpoint(
                dirpath=dirpath,
                filename="{epoch:03d}_{valid_loss:.4f}_{valid_mADE:.4f}_{valid_mFDE:.4f}",
                save_top_k=10,
                every_n_epochs=1,
                monitor="valid_loss",
                mode="min",
                save_last=True,
            )

            self.callback_list.extend([ckpt_cb_mADE, ckpt_cb_mFDE, ckpt_epoch])
            logger.info("Checkpoint callbacks added")

        if self.early_stopping:
            """Add early stopping callback"""
            early_stopping = EarlyStopping(
                monitor="valid_loss",
                patience=self.patience,
                verbose=True,
                mode="min",
                strict=True,
                min_delta=0.0001,
            )
            self.callback_list.append(early_stopping)
            logger.info(f"Early stopping callback added with patience {self.patience}")

        self.callback_list.append(
            TQDMProgressBar(refresh_rate=1, process_position=0, leave=False)
        )

    def _setup_strategy(self) -> None:
        """Set training strategy"""
        if torch.cuda.is_available() and self.use_cuda:
            self.devices = -1 if torch.cuda.device_count() > 1 else 1
            self.strategy: str | Strategy = (
                DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True)
                if self.devices == -1
                else "auto"
            )
            self.accelerator = "auto"
            logger.info(f"Using GPU training with {self.devices} devices")
        else:
            self.devices, self.strategy, self.accelerator = 1, "auto", "cpu"
            logger.info("Using CPU training")

    def train(self) -> None:
        """Run training process"""
        profiler = SimpleProfiler(dirpath=self.save_root, filename="profile")

        trainer = Trainer(
            max_epochs=self.args.max_epochs,
            logger=self.logger,
            devices=self.devices,
            strategy=self.strategy,
            accelerator=self.accelerator,
            callbacks=self.callback_list,
            fast_dev_run=self.dry_run,
            enable_checkpointing=self.store_model,
            profiler=profiler,
            precision=32,
            log_every_n_steps=50,
            gradient_clip_val=1.0,
        )

        ckpt_last = self.save_root / "checkpoints" / "last.ckpt"
        if ckpt_last.exists() and not self.overwrite:
            ckpt_path = ckpt_last
            logger.info(f"Loading checkpoint from {ckpt_last}")
            logger.info("Resuming training from last checkpoint")
        else:
            ckpt_path = None

        logger.info("Starting training process")
        trainer.fit(self.exp_module, datamodule=self.datamodule, ckpt_path=ckpt_path)
        logger.info("Training completed successfully")

    def predict(
        self, ckpt_file, save_path: Path = None, save_file_name: str = "result.pkl"
    ) -> dict:

        checkpoint = torch.load(Path(ckpt_file), map_location="cpu", weights_only=False)
        self.exp_module.load_state_dict(checkpoint["state_dict"])

        profiler = SimpleProfiler(dirpath=self.save_root, filename="profile")

        trainer = Trainer(
            accelerator="auto",
            devices=1,
            enable_checkpointing=False,
            logger=False,
            profiler=profiler,
        )

        """run prediction and save results"""
        self.exp_module.eval()

        with torch.no_grad():
            results = trainer.predict(self.exp_module, self.datamodule)

        save_results01 = {}
        for result in results:
            file_path = result["file_path"]  # [B]
            batch = result["batch"]  # (Nv)
            y_hat = result["y_hat"]  # (Nv,K,T,2)
            y = result["y"]  # (Nv,T,2)
            p = result["p"]  # (Nv,K) or None
            mask_y = result["mask_y"]  # (Nv,T)
            mask_target = result["mask_target"]  # (Nv,)

            for i in range(len(file_path)):
                batch_mask = batch == i
                file_name = Path(file_path[i]).name
                save_results01[file_name] = {
                    "y": y[batch_mask].cpu().numpy(),
                    "y_hat": y_hat[batch_mask].cpu().numpy(),
                    "p": p[batch_mask].cpu().numpy() if p is not None else None,
                    "mask_y": mask_y[batch_mask].cpu().numpy(),
                    "mask_target": mask_target[batch_mask].cpu().numpy(),
                }

        save_results02 = {
            "y": np.concatenate(
                [v["y"] for v in save_results01.values()], axis=0
            ),  # (N,T,2)
            "y_hat": np.concatenate(
                [v["y_hat"] for v in save_results01.values()], axis=0
            ),  # (N,K,T,2)
            "p": (
                np.concatenate(
                    [v["p"] for v in save_results01.values()], axis=0
                )  # (N,K)
                if save_results01[list(save_results01.keys())[0]]["p"] is not None
                else None
            ),
            "mask_y": np.concatenate(
                [v["mask_y"] for v in save_results01.values()], axis=0
            ),  # (N,T)
            "mask_target": np.concatenate(
                [v["mask_target"] for v in save_results01.values()], axis=0
            ),  # (N,)
        }

        save_results = {
            "per_sample": save_results01,
            "overall": save_results02,
        }

        # save prediction result
        if save_path:
            save_path.mkdir(parents=True, exist_ok=True)
            with open(save_path / save_file_name, "wb") as f:
                pickle.dump(save_results, f)

        return save_results


def main(args: argparse.Namespace) -> None:

    mainer = Mainer(args=args)
    # ----------------- 训练 -----------------
    mainer.train()
    # ---------------------------------------

    save_root = mainer.save_root
    ckpt_files = list((save_root / "checkpoints").glob("epoch*.ckpt"))
    
    for ckpt_file in ckpt_files:
        print(f"Predicting with checkpoint: {ckpt_file}")
        save_path = save_root / "result"
        save_name = ckpt_file.stem
        # ----------------- 预测 -----------------
        mainer.predict(
            ckpt_file=ckpt_file,
            save_path=save_path,
            save_file_name=f"{save_name}.pkl",
        )
        # ---------------------------------------

    torch.cuda.empty_cache()
    gc.collect()

parser = argparse.ArgumentParser(description="Trajectory Prediction Model Arguments")

# Base Arguments
parser.add_argument("--save-root", type=str, default="./result", help="Save Root")

# Training Arguments
parser.add_argument("--use-logger", type=bool, default=True, help="Use Logger")
parser.add_argument("--early-stopping", type=bool, default=True, help="Early Stopping")
parser.add_argument("--store-model", type=bool, default=True, help="Store Model")
parser.add_argument("--patience", type=int, default=5, help="Patience")
parser.add_argument("--use-cuda", type=bool, default=True, help="Use CUDA")
parser.add_argument("--dry-run", type=bool, default=False, help="Dry Run")
parser.add_argument("--overwrite", type=bool, default=True, help="Overwrite")
parser.add_argument("--use-now", type=bool, default=True, help="Use Now DT")
parser.add_argument("--max-epochs", type=int, default=100, help="Max Epochs")
parser.add_argument("--batch-size", type=int, default=64, help="Batch Size")
parser.add_argument("--num-workers", type=int, default=6, help="Num Workers")
parser.add_argument("--lr", type=float, default=0.001, help="Learning Rate")

# Need to be setted Arguments
parser.add_argument("--dataset", type=str, help="Dataset Name")
parser.add_argument("--model-name", type=str, help="Model Name")
parser.add_argument("--K", type=int, help="Number of Modes")
parser.add_argument("--attention-distance", type=int, help="Attention Distance")
parser.add_argument("--save-dir", type=str, help="Checkpoint Directory")
parser.add_argument("--data-path", type=str, help="Dataset Path")

if __name__ == "__main__":

    # "pstode",
    args = parser.parse_args()

    args.K = 6
    args.patience = 10
    args.attention_distance = 100
    args.model_name = "agentformer"
    args.max_epochs = 200
    args.batch_size = 32
    args.lr = 0.01
    args.dataset = "highd"
    args.data_path = "./data/highd"
    args.dataset = "exid"
    args.data_path = "./data/exid"

    main(args=args)
