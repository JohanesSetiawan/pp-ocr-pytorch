from __future__ import annotations

from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..common import ConvNormLayer


def make_divisible(value: float, divisor: int = 16) -> int:
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return new_value


def _is_stride_one(stride: int | tuple[int, int]) -> bool:
    if isinstance(stride, tuple):
        return stride == (1, 1)
    return stride == 1


def _uses_activation(stride: int | tuple[int, int]) -> bool:
    return stride != 2


class LearnableAffineBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * x + self.bias


class ActivationWithAffine(nn.Module):
    def __init__(self, activation: str = "hardswish") -> None:
        super().__init__()
        self.activation = nn.Hardswish() if activation == "hardswish" else nn.ReLU(inplace=False)
        self.lab = LearnableAffineBlock()

    def forward(self, x: Tensor) -> Tensor:
        return self.lab(self.activation(x))


class MobileSEModule(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        reduced_channels = max(channels // 4, 1)
        self.convolutions = nn.Sequential(
            OrderedDict(
                [
                    ("0", nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=True)),
                    ("1", nn.ReLU(inplace=False)),
                    ("2", nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=True)),
                    ("3", nn.Hardsigmoid()),
                ]
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        scale = self.convolutions(F.adaptive_avg_pool2d(x, output_size=1))
        return x * scale


class RepBranch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int | tuple[int, int], groups: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv_symmetric = nn.ModuleList(
            [
                ConvNormLayer(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=groups,
                    bias=False,
                    normalization_name="normalization",
                )
                for _ in range(4)
            ]
        )
        self.conv_small_symmetric = None
        if kernel_size > 1:
            self.conv_small_symmetric = ConvNormLayer(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                groups=groups,
                bias=False,
                normalization_name="normalization",
            )
        self.identity = None
        if out_channels == in_channels and _is_stride_one(stride):
            self.identity = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.lab = LearnableAffineBlock()
        self.act = ActivationWithAffine("hardswish")

    def forward(self, x: Tensor) -> Tensor:
        out = 0
        if self.identity is not None:
            out = out + self.identity(x)
        if self.conv_small_symmetric is not None:
            out = out + self.conv_small_symmetric(x)
        for branch in self.conv_symmetric:
            out = out + branch(x)
        out = self.lab(out)
        return self.act(out) if _uses_activation(self.stride) else out


class PPLCNetV3Layer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int | tuple[int, int], kernel_size: int, use_se: bool) -> None:
        super().__init__()
        self.depthwise_convolution = RepBranch(in_channels, in_channels, kernel_size, stride, in_channels)
        self.squeeze_excitation_module = MobileSEModule(in_channels) if use_se else None
        self.pointwise_convolution = RepBranch(in_channels, out_channels, 1, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.depthwise_convolution(x)
        if self.squeeze_excitation_module is not None:
            x = self.squeeze_excitation_module(x)
        return self.pointwise_convolution(x)


class EncoderStage(nn.Module):
    def __init__(self, layers: list[PPLCNetV3Layer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MobileRecEncoder(nn.Module):
    def __init__(self, scale: float = 0.95) -> None:
        super().__init__()
        stage_configs = [
            [[3, 16, 32, 1, False]],
            [[3, 32, 64, 1, False], [3, 64, 64, 1, False]],
            [[3, 64, 128, (2, 1), False], [3, 128, 128, 1, False]],
            [[3, 128, 256, (1, 2), False], [5, 256, 256, 1, False], [5, 256, 256, 1, False], [5, 256, 256, 1, False], [5, 256, 256, 1, False]],
            [[5, 256, 512, (2, 1), True], [5, 512, 512, 1, True], [5, 512, 512, (2, 1), False], [5, 512, 512, 1, False]],
        ]
        self.convolution = ConvNormLayer(3, make_divisible(16 * scale), 3, stride=2, bias=False, normalization_name="normalization")
        self.blocks = nn.ModuleList()
        for stage in stage_configs:
            layers = [
                PPLCNetV3Layer(
                    make_divisible(in_channels * scale),
                    make_divisible(out_channels * scale),
                    stride,
                    kernel_size,
                    use_se,
                )
                for kernel_size, in_channels, out_channels, stride, use_se in stage
            ]
            self.blocks.append(EncoderStage(layers))
        self.out_channels = make_divisible(512 * scale)

    def forward(self, x: Tensor) -> Tensor:
        x = self.convolution(x)
        for block in self.blocks:
            x = block(x)
        if self.training:
            x = F.adaptive_avg_pool2d(x, output_size=(1, 40))
        else:
            x = F.avg_pool2d(x, kernel_size=(3, 2))
        return x
