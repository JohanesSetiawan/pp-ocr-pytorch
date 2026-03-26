from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..common import SamePadMaxPool2d, pad_same


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1, use_act: bool = True, same_padding: bool = False) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0 if same_padding else kernel_size // 2, groups=groups, bias=False)
        self.normalization = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.use_act = use_act
        self.same_padding = same_padding
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        if self.same_padding:
            x = pad_same(x, kernel_size=self.kernel_size, stride=self.stride)
        x = self.normalization(self.convolution(x))
        return F.relu(x, inplace=False) if self.use_act else x


class LightConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, 1, use_act=False)
        self.conv2 = ConvNormAct(out_channels, out_channels, kernel_size, groups=out_channels, use_act=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(self.conv1(x))


class StemBlock(nn.Module):
    def __init__(self, in_channels: int = 3, mid_channels: int = 32, out_channels: int = 48) -> None:
        super().__init__()
        self.stem1 = ConvNormAct(in_channels, mid_channels, 3, stride=2)
        self.stem2a = ConvNormAct(mid_channels, mid_channels // 2, 2, stride=1, same_padding=True)
        self.stem2b = ConvNormAct(mid_channels // 2, mid_channels, 2, stride=1, same_padding=True)
        self.stem3 = ConvNormAct(mid_channels * 2, mid_channels, 3, stride=2)
        self.stem4 = ConvNormAct(mid_channels, out_channels, 1, stride=1)
        self.pool = SamePadMaxPool2d(kernel_size=2, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem1(x)
        x2 = self.stem2a(x)
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        return self.stem4(x)


class HGV2Block(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, kernel_size: int, layer_num: int, identity: bool, light_block: bool) -> None:
        super().__init__()
        self.identity = identity
        layer_cls = LightConvNormAct if light_block else ConvNormAct
        self.layers = nn.ModuleList([layer_cls(in_channels if idx == 0 else mid_channels, mid_channels, kernel_size) for idx in range(layer_num)])
        total_channels = in_channels + layer_num * mid_channels
        self.aggregation = nn.ModuleList([ConvNormAct(total_channels, out_channels // 2, 1), ConvNormAct(out_channels // 2, out_channels, 1)])

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        outputs = [x]
        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        x = torch.cat(outputs, dim=1)
        x = self.aggregation[0](x)
        x = self.aggregation[1](x)
        return x + identity if self.identity else x


class HGV2Stage(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, block_num: int, layer_num: int, is_downsample: bool, light_block: bool, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.downsample = None
        if is_downsample:
            self.downsample = ConvNormAct(in_channels, in_channels, 3, stride=stride, groups=in_channels, use_act=False)
        self.blocks = nn.ModuleList([
            HGV2Block(in_channels if idx == 0 else out_channels, mid_channels, out_channels, kernel_size, layer_num, idx != 0, light_block)
            for idx in range(block_num)
        ])

    def forward(self, x: Tensor) -> Tensor:
        if self.downsample is not None:
            x = self.downsample(x)
        for block in self.blocks:
            x = block(x)
        return x


class ServerBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedder = StemBlock(in_channels=3, mid_channels=32, out_channels=48)
        self.encoder = nn.Module()
        stage_config = [
            [48, 48, 128, 1, False, False, 3, 6, 2],
            [128, 96, 512, 1, True, False, 3, 6, 2],
            [512, 192, 1024, 3, True, True, 5, 6, 2],
            [1024, 384, 2048, 1, True, True, 5, 6, 2],
        ]
        self.encoder.stages = nn.ModuleList([
            HGV2Stage(in_channels, mid_channels, out_channels, block_num, layer_num, is_downsample, light_block, kernel_size, stride)
            for in_channels, mid_channels, out_channels, block_num, is_downsample, light_block, kernel_size, layer_num, stride in stage_config
        ])

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.embedder(x)
        outputs = []
        for stage in self.encoder.stages:
            x = stage(x)
            outputs.append(x)
        return outputs


class IntraclassFinal(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.convolution(x)), inplace=False)


class IntraclassBlock(nn.Module):
    def __init__(self, in_channels: int = 64, reduce_factor: int = 2) -> None:
        super().__init__()
        reduced_channels = in_channels // reduce_factor
        self.conv_reduce_channel = nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=True)
        self.vertical_long_to_small_conv_longratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(7, 1), padding=(3, 0), bias=True)
        self.vertical_long_to_small_conv_midratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(5, 1), padding=(2, 0), bias=True)
        self.vertical_long_to_small_conv_shortratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(3, 1), padding=(1, 0), bias=True)
        self.horizontal_small_to_long_conv_longratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(1, 7), padding=(0, 3), bias=True)
        self.horizontal_small_to_long_conv_midratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(1, 5), padding=(0, 2), bias=True)
        self.horizontal_small_to_long_conv_shortratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=(1, 3), padding=(0, 1), bias=True)
        self.symmetric_conv_long_longratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=7, padding=3, bias=True)
        self.symmetric_conv_long_midratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=5, padding=2, bias=True)
        self.symmetric_conv_long_shortratio = nn.Conv2d(reduced_channels, reduced_channels, kernel_size=3, padding=1, bias=True)
        self.conv_final = IntraclassFinal(reduced_channels, in_channels)

    def forward(self, x: Tensor) -> Tensor:
        x_new = self.conv_reduce_channel(x)
        x_7 = self.symmetric_conv_long_longratio(x_new) + self.vertical_long_to_small_conv_longratio(x_new) + self.horizontal_small_to_long_conv_longratio(x_new)
        x_5 = self.symmetric_conv_long_midratio(x_7) + self.vertical_long_to_small_conv_midratio(x_7) + self.horizontal_small_to_long_conv_midratio(x_7)
        x_3 = self.symmetric_conv_long_shortratio(x_5) + self.vertical_long_to_small_conv_shortratio(x_5) + self.horizontal_small_to_long_conv_shortratio(x_5)
        return x + self.conv_final(x_3)


class LKPAN(nn.Module):
    def __init__(self, in_channels: list[int], out_channels: int = 256) -> None:
        super().__init__()
        quarter_channels = out_channels // 4
        self.input_channel_adjustment_convolution = nn.ModuleList([nn.Conv2d(channels, out_channels, kernel_size=1, bias=False) for channels in in_channels])
        self.input_feature_projection_convolution = nn.ModuleList([nn.Conv2d(out_channels, quarter_channels, kernel_size=9, padding=4, bias=False) for _ in in_channels])
        self.path_aggregation_head_convolution = nn.ModuleList([nn.Conv2d(quarter_channels, quarter_channels, kernel_size=3, padding=1, stride=2, bias=False) for _ in range(3)])
        self.path_aggregation_lateral_convolution = nn.ModuleList([nn.Conv2d(quarter_channels, quarter_channels, kernel_size=9, padding=4, bias=False) for _ in in_channels])
        self.intraclass_blocks = nn.ModuleList([IntraclassBlock(in_channels=quarter_channels, reduce_factor=2) for _ in in_channels])

    def forward(self, features: list[Tensor]) -> Tensor:
        c2, c3, c4, c5 = features
        in5 = self.input_channel_adjustment_convolution[3](c5)
        in4 = self.input_channel_adjustment_convolution[2](c4)
        in3 = self.input_channel_adjustment_convolution[1](c3)
        in2 = self.input_channel_adjustment_convolution[0](c2)
        out4 = in4 + F.interpolate(in5, scale_factor=2, mode="nearest")
        out3 = in3 + F.interpolate(out4, scale_factor=2, mode="nearest")
        out2 = in2 + F.interpolate(out3, scale_factor=2, mode="nearest")
        f5 = self.input_feature_projection_convolution[3](in5)
        f4 = self.input_feature_projection_convolution[2](out4)
        f3 = self.input_feature_projection_convolution[1](out3)
        f2 = self.input_feature_projection_convolution[0](out2)
        pan3 = f3 + self.path_aggregation_head_convolution[0](f2)
        pan4 = f4 + self.path_aggregation_head_convolution[1](pan3)
        pan5 = f5 + self.path_aggregation_head_convolution[2](pan4)
        p2 = self.path_aggregation_lateral_convolution[0](f2)
        p3 = self.path_aggregation_lateral_convolution[1](pan3)
        p4 = self.path_aggregation_lateral_convolution[2](pan4)
        p5 = self.path_aggregation_lateral_convolution[3](pan5)
        p5 = self.intraclass_blocks[3](p5)
        p4 = self.intraclass_blocks[2](p4)
        p3 = self.intraclass_blocks[1](p3)
        p2 = self.intraclass_blocks[0](p2)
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


class BinarizeHead(nn.Module):
    def __init__(self, in_channels: int = 256) -> None:
        super().__init__()
        mid_channels = in_channels // 4
        self.conv_down = HeadConvNorm(in_channels, mid_channels)
        self.conv_up = HeadDeconvNorm(mid_channels, mid_channels)
        self.conv_final = nn.ConvTranspose2d(mid_channels, 1, kernel_size=2, stride=2, bias=True)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.conv_down(x)
        x = self.conv_up(x)
        features = x
        return torch.sigmoid(self.conv_final(x)), features


class LocalRefinementBackbone(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.convolution(x)), inplace=False)


class LocalRefinementModule(nn.Module):
    def __init__(self, in_channels: int = 64) -> None:
        super().__init__()
        self.convolution_backbone = LocalRefinementBackbone(in_channels + 1, in_channels)
        self.convolution_final = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

    def forward(self, x: Tensor, shrink_map: Tensor) -> Tensor:
        out = torch.cat([shrink_map, x], dim=1)
        out = self.convolution_backbone(out)
        return torch.sigmoid(self.convolution_final(out))


class PFHeadLocal(nn.Module):
    def __init__(self, in_channels: int = 256) -> None:
        super().__init__()
        self.binarize_head = BinarizeHead(in_channels)
        self.local_refinement_module = LocalRefinementModule(in_channels=in_channels // 4)

    def forward(self, x: Tensor) -> Tensor:
        shrink_map, features = self.binarize_head(x)
        refined = self.local_refinement_module(F.interpolate(features, scale_factor=2, mode="nearest"), shrink_map)
        return 0.5 * (shrink_map + refined)


class ServerDetBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = ServerBackbone()
        self.neck = LKPAN(in_channels=[128, 512, 1024, 2048], out_channels=256)

    def forward(self, x: Tensor) -> Tensor:
        return self.neck(self.backbone(x))


class PPOCRV5ServerDetModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = ServerDetBody()
        self.head = PFHeadLocal(in_channels=256)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return {"maps": self.head(self.model(x))}
