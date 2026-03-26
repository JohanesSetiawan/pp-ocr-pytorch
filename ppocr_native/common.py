from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return (value, value)


def pad_same(
    x: Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] = 1,
    dilation: int | tuple[int, int] = 1,
    value: float = 0.0,
) -> Tensor:
    kernel_h, kernel_w = _to_2tuple(kernel_size)
    stride_h, stride_w = _to_2tuple(stride)
    dil_h, dil_w = _to_2tuple(dilation)
    _, _, height, width = x.shape
    out_h = math.ceil(height / stride_h)
    out_w = math.ceil(width / stride_w)
    pad_h = max((out_h - 1) * stride_h + (kernel_h - 1) * dil_h + 1 - height, 0)
    pad_w = max((out_w - 1) * stride_w + (kernel_w - 1) * dil_w + 1 - width, 0)
    if pad_h == 0 and pad_w == 0:
        return x
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), value=value)


class SamePadMaxPool2d(nn.Module):
    def __init__(self, kernel_size: int | tuple[int, int], stride: int | tuple[int, int]):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        x = pad_same(x, kernel_size=self.kernel_size, stride=self.stride, value=float("-inf"))
        return F.max_pool2d(x, kernel_size=self.kernel_size, stride=self.stride)


class ConvNormLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = False,
        normalization_name: str = "normalization",
        activation: nn.Module | None = None,
        same_padding: bool = False,
    ) -> None:
        super().__init__()
        padding = 0 if same_padding else _to_2tuple(kernel_size)[0] // 2
        self.same_padding = same_padding
        self.kernel_size = kernel_size
        self.stride = stride
        self.convolution = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        norm = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        setattr(self, normalization_name, norm)
        self._normalization_name = normalization_name
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        if self.same_padding:
            x = pad_same(x, kernel_size=self.kernel_size, stride=self.stride)
        x = self.convolution(x)
        x = getattr(self, self._normalization_name)(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


def load_model_weights(model: nn.Module, weights_path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    weights_path = Path(weights_path)
    if weights_path.suffix == ".safetensors":
        state_dict = load_file(str(weights_path), device=str(device))
    else:
        state_dict = torch.load(str(weights_path), map_location=device, weights_only=False)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    filtered_missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if filtered_missing or unexpected:
        raise RuntimeError(
            "Native PyTorch weight loading failed. "
            f"Missing keys: {filtered_missing}. Unexpected keys: {unexpected}."
        )
    return model


def move_to_device(items: Iterable[Tensor], device: str | torch.device) -> list[Tensor]:
    return [item.to(device) for item in items]
