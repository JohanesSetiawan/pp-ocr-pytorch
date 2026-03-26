from __future__ import annotations

import torch
from torch import Tensor, nn

from ..detection.server import ConvNormAct, HGV2Stage
from ..common import SamePadMaxPool2d


class StemBlockRec(nn.Module):
    def __init__(self, in_channels: int = 3, mid_channels: int = 32, out_channels: int = 48) -> None:
        super().__init__()
        self.stem1 = ConvNormAct(in_channels, mid_channels, 3, stride=2)
        self.stem2a = ConvNormAct(mid_channels, mid_channels // 2, 2, stride=1, same_padding=True)
        self.stem2b = ConvNormAct(mid_channels // 2, mid_channels, 2, stride=1, same_padding=True)
        self.stem3 = ConvNormAct(mid_channels * 2, mid_channels, 3, stride=1)
        self.stem4 = ConvNormAct(mid_channels, out_channels, 1, stride=1)
        self.pool = SamePadMaxPool2d(kernel_size=2, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem1(x)
        x2 = self.stem2a(x)
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        if x1.shape[-2:] != x2.shape[-2:]:
            pad_w = x2.shape[-1] - x1.shape[-1]
            pad_h = x2.shape[-2] - x1.shape[-2]
            x1 = nn.functional.pad(x1, (0, pad_w, 0, pad_h))
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        return self.stem4(x)


class ServerRecBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedder = StemBlockRec(in_channels=3, mid_channels=32, out_channels=48)
        self.encoder = nn.Module()
        stage_config = [
            [48, 48, 128, 1, True, False, 3, 6, (2, 1)],
            [128, 96, 512, 1, True, False, 3, 6, (1, 2)],
            [512, 192, 1024, 3, True, True, 5, 6, (2, 1)],
            [1024, 384, 2048, 1, True, True, 5, 6, (2, 1)],
        ]
        self.encoder.stages = nn.ModuleList([
            HGV2Stage(in_channels, mid_channels, out_channels, block_num, layer_num, is_downsample, light_block, kernel_size, stride)
            for in_channels, mid_channels, out_channels, block_num, is_downsample, light_block, kernel_size, layer_num, stride in stage_config
        ])
        self.out_channels = 2048

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedder(x)
        for stage in self.encoder.stages:
            x = stage(x)
        if self.training:
            x = nn.functional.adaptive_avg_pool2d(x, output_size=(1, 40))
        else:
            x = nn.functional.avg_pool2d(x, kernel_size=(3, 2))
        return x
