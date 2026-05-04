# !/usr/bin/env python3
# encoding: utf-8
"""
@author: liuwz
@email: liuwz03@163.com
@file: dataset.py
"""
from pathlib import Path
import pickle
import argparse

import numpy as np
import networkx as nx
import torch
from torch_geometric.data import HeteroData, Dataset

HIGHD_NORMAL_VALUES = [
    # mean, std, min, max
    (226.67447, 118.04477, 9.74142, 446.81025),  # 0 xCenter
    (5.52080, 2.83252, 0.87308, 10.65667),  # 1 yCenter
    (29.24625, 5.33205, 16.26600, 51.82200),  # 2 xVelocity
    (0.00747, 0.17986, -1.69767, 1.79183),  # 3 yVelocity
    (0.00624, 0.31626, -3.26000, 2.50333),  # 4 xAcceleration
    (0.00101, 0.07957, -0.75433, 0.80000),  # 5 yAcceleration
    (0.00022, 0.01148, -0.26501, 0.21341),  # 6 heading
    (0, 1, 0, 1),  # 7 width
    (0, 1, 0, 1),  # 8 height
]

EXID_NORMAL_VALUES = [
    # mean, std, min, max
    (205.61580, 116.92806, 0.09345, 417.10076),  # 0 xCenter
    (24.59094, 10.24854, 0.00000, 42.98219),  # 1 yCenter
    (25.77003, 6.12835, 9.23230, 48.09829),  # 2 xVelocity
    (0.52711, 1.50874, -6.31948, 8.84274),  # 3 yVelocity
    (0.04408, 0.38220, -2.36907, 2.58011),  # 4 xAcceleration
    (-0.06725, 0.37534, -1.95990, 1.13194),  # 5 yAcceleration
    (0.00041, 0.00156, -0.01055, 0.01289),  # 6 heading
    (0, 1, 0, 1),  # 7 width
    (0, 1, 0, 1),  # 8 height
]


def norm_data(d: torch.Tensor, normal_values: list | None) -> torch.Tensor:
    """Normalize trajectory data."""
    if normal_values is None:
        return d

    normal_values = torch.tensor(
        normal_values, dtype=d.dtype, device=d.device
    ).T  # [4, F]

    normal_mean = normal_values[[0], :]
    normal_std = normal_values[[1], :]

    if d.dim() == 3:
        normal_mean = normal_mean.unsqueeze(0)  # [1, 1, F]
        normal_std = normal_std.unsqueeze(0)  # [1, 1, F]

    normal_d = (d - normal_mean) / normal_std  # normalization by z-score
    return normal_d


def renorm_data(d: torch.Tensor, normal_values: list | None) -> torch.Tensor:
    """Renormalize trajectory data."""
    if normal_values is None:
        return d

    normal_values = torch.tensor(
        normal_values, dtype=d.dtype, device=d.device
    ).T  # [4, F]

    normal_mean = normal_values[[0], :]
    normal_std = normal_values[[1], :]

    if d.dim() == 3:
        normal_mean = normal_mean.unsqueeze(0)  # [1, 1, F]
        normal_std = normal_std.unsqueeze(0)  # [1, 1, F]

    renorm_d = d * normal_std + normal_mean  # renormalization by z-score
    return renorm_d


def temporal_mask_targets(S, p, ego_idx=0):
    """
    S: (N, T, F)
    p: masking ratio over time dimension for each target vehicle
    ego_idx: index of ego vehicle (default 0, not masked)
    """
    N, T, F = S.shape
    S_masked = S.clone()  # or np.copy for numpy

    block_len = int(T * p)
    if block_len < 1:
        block_len = 1

    for i in range(N):
        if i == ego_idx:
            continue  # 不掩码自车（如果你希望也掩，可以去掉这一行）

        start = np.random.randint(0, T - block_len)
        end = start + block_len

        # 将该时间段内该车的所有特征置为 0（表示“不可观测”）
        S_masked[i, start:end, :] = 0.0

    return S_masked


class CustomDataset(Dataset):
    """Dataset class for handling HighD data.

    This class provides functionality to load and process HighD dataset files,
    converting them into HeteroData format for use with PyTorch Geometric.
    """

    def __init__(self, args: argparse.Namespace, stage: str) -> None:
        """Initialize the dataset."""
        super().__init__()

        self._attention_distance = args.attention_distance
        self._dataset = args.dataset
        self.p = args.p if hasattr(args, "p") else 0.0

        self._normal_values = None  # 默认不归一化

        stage_dir = Path(args.data_path) / stage

        self._file_list = [*stage_dir.glob("*.pkl")]

        print(f"Initialized {stage.upper()} dataset with {len(self._file_list)} files")

    def len(self) -> int:
        """Get number of samples in dataset."""
        return len(self._file_list)

    def get(self, idx: int) -> HeteroData:
        """Get a single data sample."""
        file_path = self._file_list[idx]

        with open(file_path, "rb") as f:
            data_dict = pickle.load(f)

        keep_index = data_dict["vehicle_select"][self._attention_distance]

        return self.process_data(data_dict, keep_index, file_path)

    def process_data(self, data_dict, keep_index, file_path) -> HeteroData:
        """Process agent-related data."""
        # Extract and normalize trajectory data

        # data arrays
        observation = torch.from_numpy(data_dict["observation"])[keep_index]
        prediction = torch.from_numpy(data_dict["prediction"])[keep_index]

        # Process masks
        observation_mask = torch.from_numpy(data_dict["observation_mask"])[keep_index]
        prediction_mask = torch.from_numpy(data_dict["prediction_mask"])[keep_index]

        ego_mask = torch.zeros((len(keep_index),), dtype=torch.bool)
        ego_mask[0] = True

        target_mask = torch.ones((len(keep_index),), dtype=torch.bool)
        target_mask[0] = False

        vehicle_class = [data_dict["vehicle_class"][i] for i in keep_index]
        # HighD: Car [0, 1] Truck [1, 0] others [0, 0]
        vehicle_onehot = torch.zeros((len(vehicle_class), 2), dtype=torch.float32)
        for i in range(len(vehicle_class)):
            if vehicle_class[i].lower() == "car":
                vehicle_onehot[i, 0] = 1.0
            elif vehicle_class[i].lower() == "truck":
                vehicle_onehot[i, 1] = 1.0
            else:
                continue

        # construct vehicle relationship graph based on distance
        position = observation[..., -1, :2]  # [N, 2]
        p1, p2 = position.unsqueeze(0), position.unsqueeze(1)
        dist = (p1 - p2).norm(dim=-1)  # [N, N]
        adjacency = (dist <= self._attention_distance // 2) & (dist > 0)  # [N, N]
        v2v = torch.nonzero(adjacency, as_tuple=False).t().contiguous()  # [2, E]

        # normalize trajectory data
        if self._normal_values is not None:
            observation = norm_data(observation, self._normal_values)
            prediction = norm_data(prediction, self._normal_values)

        # temporal mask for prediction inputs
        observation = temporal_mask_targets(observation, self.p, ego_idx=0)

        data = HeteroData()
        data["agent"].file_path = file_path
        data["agent"].x = observation.to(torch.float32)  # [N, T_in, F]
        data["agent"].y = prediction.to(torch.float32)  # [N, T_out, F]
        data["agent"].mask_x = observation_mask.to(torch.bool)  # [N, T_in]
        data["agent"].mask_y = prediction_mask.to(torch.bool)  # [N, T_out]
        data["agent"].mask_target = target_mask.to(torch.bool)  # [N, ]
        data["agent"].onehot = vehicle_onehot.to(torch.float32)  # [N, 2]
        data["agent", "to", "agent"].edge_index = v2v.to(torch.long)  # [2, E]

        data = self.process_road(data_dict, data)
        return data

    def process_road(self, data_dict, data) -> HeteroData:
        """Process road-related data."""

        if self._dataset == "highd":
            # graph_b: boundary graph
            # graph_c: centerline graph
            graph_b, graph_c = data_dict["graph"]

            graph_b = nx.convert_node_labels_to_integers(
                graph_b, label_attribute="node_id"
            )
            graph_c = nx.convert_node_labels_to_integers(
                graph_c, label_attribute="node_id"
            )

            # Boundary graph
            # ============= 节点关系 =============
            gb_edge_index = torch.tensor(
                [[start, end] for start, end, attr in graph_b.edges(data=True)],
                dtype=torch.long,
            ).t()
            # ============= 边属性 =============
            gb_edge_attr = torch.tensor(
                [
                    [
                        attr["center_x"],
                        attr["center_y"],
                        attr["length"],
                        attr["heading"],
                    ]
                    for _, _, attr in graph_b.edges(data=True)
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gb_edge_attr = norm_data(
                    gb_edge_attr,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )
            # ============= 节点属性 =============
            gb_nodes = torch.tensor(
                [
                    [
                        node_d["x"],
                        node_d["y"],
                        1 if node_d["type"] == "static" else 0,
                        node_d["line_index"],
                    ]
                    for _, node_d in graph_b.nodes(data=True)
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gb_nodes = norm_data(
                    gb_nodes,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )

            # Centerline graph
            # ============= 节点关系 =============
            gc_edge_index = torch.tensor(
                [
                    [start, end]
                    for start, end, attr in graph_c.edges(data=True)
                    if attr["type"] == "forward"
                ],
                dtype=torch.long,
            ).t()
            # ============= 边属性 =============
            gc_edge_attr = torch.tensor(
                [
                    [
                        attr["center_x"],
                        attr["center_y"],
                        attr["length"],
                        attr["heading"],
                    ]
                    for _, _, attr in graph_c.edges(data=True)
                    if attr["type"] == "forward"
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gc_edge_attr = norm_data(
                    gc_edge_attr,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )
            # ============= 节点属性 =============
            gc_nodes = torch.tensor(
                [
                    [
                        node_d["x"],
                        node_d["y"],
                        node_d["line_index"],
                    ]
                    for _, node_d in graph_c.nodes(data=True)
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gc_nodes = norm_data(
                    gc_nodes,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                    ],
                )

            data["boundary"].x = gb_nodes  # [N_b, F]
            data["boundary", "to", "boundary"].edge_index = gb_edge_index  # [2, E]
            data["boundary", "to", "boundary"].edge_attr = gb_edge_attr  # [E, F]
            data["centerline"].x = gc_nodes  # [N_c, F]
            data["centerline", "to", "centerline"].edge_index = gc_edge_index  # [2, E]
            data["centerline", "to", "centerline"].edge_attr = gc_edge_attr  # [E, F]

        if self._dataset == "exid":
            # graph_b: boundary graph
            # graph_c: centerline graph
            graph_b, graph_c = data_dict["graph"]
            # driving_dir = data_dict["driving_direction"]
            driving_dir = 1  # 统一使用正向车道

            graph_b = nx.convert_node_labels_to_integers(
                graph_b, label_attribute="node_id"
            )
            graph_c = nx.convert_node_labels_to_integers(
                graph_c, label_attribute="node_id"
            )

            # Boundary graph
            # ============= 节点关系 =============
            gb_edge_index = torch.tensor(
                [
                    [start, end]
                    for start, end, attr in graph_b.edges(data=True)
                    if attr["driving_dir"] == driving_dir
                ],
                dtype=torch.long,
            ).t()
            # ============= 边属性 =============
            gb_edge_attr = torch.tensor(
                [
                    [
                        attr["center_x"],
                        attr["center_y"],
                        attr["segment_length"],
                        attr["segment_heading"],
                        1 if attr["onramp"] else 0,
                        (
                            1
                            if attr["way_tags"] == "road_border"
                            else 0 if attr["way_tags"] == "line_thin_dashed" else -1
                        ),
                        1 if attr["one_way"] else 0,
                    ]
                    for _, _, attr in graph_b.edges(data=True)
                    if attr["driving_dir"] == driving_dir
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gb_edge_attr = norm_data(
                    gb_edge_attr,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),  # segment_length
                        (0, 1, 0, 1),  # segment_heading
                        (0, 1, 0, 1),  # onramp
                        (0, 1, 0, 1),  # way_tags
                        (0, 1, 0, 1),  # one_way
                    ],
                )
            # ============= 节点属性 =============
            gb_nodes = torch.tensor(
                [
                    [
                        node_d["x"],
                        node_d["y"],
                        1 if node_d["onramp"] else 0,
                        (
                            1
                            if node_d["way_tags"] == "road_border"
                            else 0 if node_d["way_tags"] == "line_thin_dashed" else -1
                        ),
                        1 if node_d["one_way"] else 0,
                    ]
                    for _, node_d in graph_b.nodes(data=True)
                    if node_d["driving_dir"] == driving_dir
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gb_nodes = norm_data(
                    gb_nodes,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )

            # Centerline graph
            # ============= 节点关系 =============
            gc_edge_index = torch.tensor(
                [
                    [start, end]
                    for start, end, attr in graph_c.edges(data=True)
                    if attr["type"] == "forward" and attr["driving_dir"] == driving_dir
                ],
                dtype=torch.long,
            ).t()
            # ============= 边属性 =============
            gc_edge_attr = torch.tensor(
                [
                    [
                        attr["center_x"],
                        attr["center_y"],
                        attr["segment_length"],
                        attr["segment_heading"],
                        1 if attr["onramp"] else 0,
                        1 if attr["one_way"] else 0,
                    ]
                    for _, _, attr in graph_c.edges(data=True)
                    if attr["type"] == "forward" and attr["driving_dir"] == driving_dir
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gc_edge_attr = norm_data(
                    gc_edge_attr,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )
            # ============= 节点属性 =============
            gc_nodes = torch.tensor(
                [
                    [
                        node_d["x"],
                        node_d["y"],
                        1 if node_d["onramp"] else 0,
                        1 if node_d["one_way"] else 0,
                    ]
                    for _, node_d in graph_c.nodes(data=True)
                    if node_d["driving_dir"] == driving_dir
                ],
                dtype=torch.float32,
            )

            if self._normal_values is not None:
                gc_nodes = norm_data(
                    gc_nodes,
                    [
                        self._normal_values[0],
                        self._normal_values[1],
                        (0, 1, 0, 1),
                        (0, 1, 0, 1),
                    ],
                )

            data["boundary"].x = gb_nodes  # [N_b, F]
            data["boundary", "to", "boundary"].edge_index = gb_edge_index  # [2, E]
            data["boundary", "to", "boundary"].edge_attr = gb_edge_attr  # [E, F]
            data["centerline"].x = gc_nodes  # [N_c, F]
            data["centerline", "to", "centerline"].edge_index = gc_edge_index  # [2, E]
            data["centerline", "to", "centerline"].edge_attr = gc_edge_attr  # [E, F]

        return data
