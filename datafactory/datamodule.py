# !/usr/bin/env python3
# encoding: utf-8
"""
@author: liuwz
@email: liuwz03@163.com
@file: datamodule.py
"""
import argparse

from lightning import LightningDataModule
from torch_geometric.data import HeteroData, Dataset
from torch_geometric.loader import DataLoader


class BaseDataModule(LightningDataModule):
    """Lightning DataModule for handling ExiD dataset.

    This my manages the loading and preparation of ExiD dataset for training,
    validation and testing phases.

    Attributes:
        train: Training dataset
        valid: Validation dataset
        test: Testing dataset
    """

    def __init__(self, args: argparse.Namespace, dataset_module: Dataset) -> None:
        """Initialize the DataModule.

        Args:
            config_path: Path to configuration file

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        super().__init__()

        self.args = args

        self.train = dataset_module(args, stage="train")
        self.valid = dataset_module(args, stage="valid")
        self.test = dataset_module(args, stage="test")

    def train_dataloader(self) -> DataLoader:
        """Create training dataloader."""
        return DataLoader(
            self.train,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader."""
        return DataLoader(
            self.valid,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test dataloader."""
        return DataLoader(
            self.test,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
        )

    def predict_dataloader(self) -> DataLoader:
        """Create dataloader for prediction."""
        return DataLoader(
            self.test,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            persistent_workers=True,
            drop_last=False,
        )

    def get_sample_data(self) -> HeteroData:
        """Get a sample batch of data for testing/debugging."""
        dataloader = self.train_dataloader()
        return next(iter(dataloader))
