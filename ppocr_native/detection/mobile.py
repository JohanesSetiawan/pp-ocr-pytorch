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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, groups: int) -> None:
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
        if out_channels == in_channels and stride == 1:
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
        return out if self.stride == 2 else self.act(out)


class PPLCNetV3Layer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, kernel_size: int, use_se: bool) -> None:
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


class MobileBackboneEncoder(nn.Module):
    def __init__(self, scale: float = 0.75) -> None:
        super().__init__()
        stage_configs = [
            [[3, 16, 32, 1, False]],
            [[3, 32, 64, 2, False], [3, 64, 64, 1, False]],
            [[3, 64, 128, 2, False], [3, 128, 128, 1, False]],
            [[3, 128, 256, 2, False], [5, 256, 256, 1, False], [5, 256, 256, 1, False], [5, 256, 256, 1, False], [5, 256, 256, 1, False]],
            [[5, 256, 512, 2, True], [5, 512, 512, 1, True], [5, 512, 512, 1, False], [5, 512, 512, 1, False]],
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

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.convolution(x)
        outputs = []
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx >= 1:
                outputs.append(x)
        return outputs


class NeckSEBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        reduced_channels = max(channels // 4, 1)
        self.conv1 = nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        scale = F.adaptive_avg_pool2d(x, output_size=1)
        scale = F.relu(self.conv1(scale), inplace=False)
        scale = F.hardsigmoid(self.conv2(scale))
        return x * scale


class RSELayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, shortcut: bool = True) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.squeeze_excitation_block = NeckSEBlock(out_channels)
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        x = self.in_conv(x)
        se = self.squeeze_excitation_block(x)
        return x + se if self.shortcut else se


class RSEFPN(nn.Module):
    def __init__(self, layer_list_out_channels: list[int], out_channels: int = 96) -> None:
        super().__init__()
        quarter_channels = out_channels // 4
        self.insert_conv = nn.ModuleList([RSELayer(channels, out_channels, 1, shortcut=True) for channels in layer_list_out_channels])
        self.input_conv = nn.ModuleList([RSELayer(out_channels, quarter_channels, 3, shortcut=True) for _ in layer_list_out_channels])

    def forward(self, features: list[Tensor]) -> Tensor:
        c2, c3, c4, c5 = features
        in5 = self.insert_conv[3](c5)
        in4 = self.insert_conv[2](c4)
        in3 = self.insert_conv[1](c3)
        in2 = self.insert_conv[0](c2)
        out4 = in4 + F.interpolate(in5, scale_factor=2, mode="nearest")
        out3 = in3 + F.interpolate(out4, scale_factor=2, mode="nearest")
        out2 = in2 + F.interpolate(out3, scale_factor=2, mode="nearest")
        p5 = self.input_conv[3](in5)
        p4 = self.input_conv[2](out4)
        p3 = self.input_conv[1](out3)
        p2 = self.input_conv[0](out2)
        p5 = F.interpolate(p5, scale_factor=8, mode="nearest")
        p4 = F.interpolate(p4, scale_factor=4, mode="nearest")
        p3 = F.interpolate(p3, scale_factor=2, mode="nearest")
        return torch.cat([p5, p4, p3, p2], dim=1)


class HeadConvNorm(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.convolution(x)), inplace=False)


class HeadDeconvNorm(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convolution = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.convolution(x)), inplace=False)


class DBHead(nn.Module):
    def __init__(self, in_channels: int = 96) -> None:
        super().__init__()
        mid_channels = in_channels // 4
        self.conv_down = HeadConvNorm(in_channels, mid_channels)
        self.conv_up = HeadDeconvNorm(mid_channels, mid_channels)
        self.conv_final = nn.ConvTranspose2d(mid_channels, 1, kernel_size=2, stride=2, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_down(x)
        x = self.conv_up(x)
        return torch.sigmoid(self.conv_final(x))


class MobileDetBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.encoder = MobileBackboneEncoder(scale=0.75)
        self.layer = nn.ModuleList([nn.Conv2d(48, 12, 1, bias=True), nn.Conv2d(96, 18, 1, bias=True), nn.Conv2d(192, 42, 1, bias=True), nn.Conv2d(384, 360, 1, bias=True)])
        self.neck = RSEFPN(layer_list_out_channels=[12, 18, 42, 360], out_channels=96)

    def forward(self, x: Tensor) -> Tensor:
        features = self.backbone.encoder(x)
        projected = [layer(feature) for layer, feature in zip(self.layer, features)]
        return self.neck(projected)


class PPOCRV5MobileDetModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = MobileDetBody()
        self.head = DBHead(in_channels=96)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return {"maps": self.head(self.model(x))}
