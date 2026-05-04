# !/usr/bin/env python3
# encoding: utf-8
"""
@author: wz leu
@email: liuwz03@163.com
@file: config.py
@desc: TODO: 
"""


class Config:
    dt = 0.2  # 时间步长
    frame_rate = 5
    input_dim = 7
    input_frame = 15
    output_dim = 5  # x, y, logσa, logσb, ρ
    output_frame = 25
    # K = None  # 需设定

    ode_method = 'euler'

    bidirectional = True
    dropout = 0.1
    fusion_dim = 64

    def __init__(self, num_modes: int):

        if num_modes == 1:
            self.hidden_dims = [128]
            self.num_layers = [1]
            self.num_heads = [4]
        elif num_modes == 3:
            self.hidden_dims = [32, 64, 128]
            self.num_layers = [1, 1, 1]
            self.num_heads = [1, 2, 4]
        elif num_modes == 6:
            self.hidden_dims = [32, 32, 64, 64, 128, 128]
            self.num_layers = [1, 1, 1, 1, 1, 1]
            self.num_heads = [1, 1, 2, 2, 4, 4]
        elif num_modes == 9:
            self.hidden_dims = [32, 32, 32, 64, 64, 64, 128, 128, 128]
            self.num_layers = [1, 1, 1, 1, 1, 1, 1, 1, 1]
            self.num_heads = [1, 1, 1, 2, 2, 2, 4, 4, 4]
        else:
            raise ValueError(f"Unsupported num_modes: {num_modes}")


if __name__ == '__main__':
    pass
