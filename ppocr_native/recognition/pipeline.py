from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..common import load_model_weights
from ..detection.pipeline import DetectionPredictor, draw_text_boxes
from .mobile import MobileRecEncoder
from .server import ServerRecBackbone
from .postprocess import postprocess_recognition_text


class RecConvBNLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int] | int, activation: nn.Module | None = None) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            padding = kernel_size // 2
        else:
            padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.convolution = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.normalization = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.activation = activation if activation is not None else nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.convolution(x)
        x = self.normalization(x)
        return self.activation(x)


class SVTRSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.projection = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attention = torch.softmax(q @ k.transpose(-2, -1), dim=-1)
        x = (attention @ v).transpose(1, 2).reshape(batch_size, seq_len, channels)
        return self.projection(x)


class SVTRMlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SVTRBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, qkv_bias: bool = True) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.self_attn = SVTRSelfAttention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = SVTRMlp(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CTCEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dims: int = 120, dims: int = 120, depth: int = 2, kernel_size: tuple[int, int] = (1, 3), num_heads: int = 8, qkv_bias: bool = True, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        reduced = in_channels // 8
        self.conv_block = nn.ModuleList([
            RecConvBNLayer(in_channels, reduced, kernel_size=kernel_size, activation=nn.SiLU()),
            RecConvBNLayer(reduced, hidden_dims, kernel_size=1, activation=nn.SiLU()),
            RecConvBNLayer(hidden_dims, in_channels, kernel_size=1, activation=nn.SiLU()),
            RecConvBNLayer(in_channels * 2, reduced, kernel_size=kernel_size, activation=nn.SiLU()),
            RecConvBNLayer(reduced, dims, kernel_size=1, activation=nn.SiLU()),
        ])
        self.svtr_block = nn.ModuleList([SVTRBlock(dim=hidden_dims, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_dims, eps=1e-6)
        self.out_channels = dims

    def forward(self, x: Tensor) -> Tensor:
        guide = x
        z = self.conv_block[0](x)
        z = self.conv_block[1](z)
        batch_size, channels, height, width = z.shape
        z = z.flatten(2).transpose(1, 2)
        for block in self.svtr_block:
            z = block(z)
        z = self.norm(z)
        z = z.transpose(1, 2).reshape(batch_size, channels, height, width)
        z = self.conv_block[2](z)
        z = torch.cat([guide, z], dim=1)
        z = self.conv_block[3](z)
        z = self.conv_block[4](z)
        assert z.shape[2] == 1, f'Expected recognition feature height=1, got {z.shape}'
        return z.squeeze(2).transpose(1, 2)


class CTCRecognitionHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 18385) -> None:
        super().__init__()
        self.encoder = CTCEncoder(in_channels=in_channels, hidden_dims=120, dims=120, depth=2, kernel_size=(1, 3), num_heads=8, qkv_bias=True, mlp_ratio=2.0)
        self.head = nn.Linear(120, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encoder(x))


class MobileRecognitionModel(nn.Module):
    def __init__(self, out_channels: int = 18385) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.backbone = nn.Module()
        self.model.backbone.encoder = MobileRecEncoder(scale=0.95)
        self.head = CTCRecognitionHead(in_channels=self.model.backbone.encoder.out_channels, out_channels=out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.model.backbone.encoder(x))


class ServerRecognitionModel(nn.Module):
    def __init__(self, out_channels: int = 18385) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.backbone = ServerRecBackbone()
        self.head = CTCRecognitionHead(in_channels=self.model.backbone.out_channels, out_channels=out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.model.backbone(x))


def build_recognition_model(model_type: str) -> nn.Module:
    model_type = model_type.lower()
    if model_type in {'pp_ocrv5_mobile_rec', 'mobile_rec', 'mobile'}:
        return MobileRecognitionModel()
    if model_type in {'pp_ocrv5_server_rec', 'server_rec', 'server'}:
        return ServerRecognitionModel()
    raise ValueError(f'Unsupported recognition model type: {model_type}')


def infer_recognition_model_type(weights_path: str | Path) -> str:
    name = Path(weights_path).name.lower()
    if 'mobile_rec' in name:
        return 'pp_ocrv5_mobile_rec'
    if 'server_rec' in name:
        return 'pp_ocrv5_server_rec'
    raise ValueError(f'Unable to infer recognition model type from weights name: {weights_path}')


def load_recognition_model(weights_path: str | Path, model_type: str | None = None, device: str | torch.device = 'cpu') -> nn.Module:
    if model_type is None:
        model_type = infer_recognition_model_type(weights_path)
    model = build_recognition_model(model_type)
    load_model_weights(model, weights_path=weights_path, device=device)
    model.to(device)
    model.eval()
    return model


def load_character_list(character_dict_path: str | Path, use_space_char: bool = True) -> list[str]:
    characters = Path(character_dict_path).read_text(encoding='utf-8', errors='ignore').splitlines()
    if use_space_char:
        characters.append(' ')
    return ['blank'] + characters


def preprocess_recognition_image(image: np.ndarray, image_shape: tuple[int, int, int] = (3, 48, 320), dynamic_width: bool = True) -> tuple[Tensor, float]:
    img_c, img_h, base_img_w = image_shape
    h, w = image.shape[:2]
    ratio = w / float(max(h, 1))
    img_w = base_img_w
    if dynamic_width:
        max_wh_ratio = max(base_img_w / float(img_h), ratio)
        img_w = int(img_h * max_wh_ratio)
    resized_w = img_w if int(np.ceil(img_h * ratio)) > img_w else int(np.ceil(img_h * ratio))
    resized = cv2.resize(image, (resized_w, img_h)).astype('float32') / 255.0
    resized = resized.transpose((2, 0, 1))
    resized = (resized - 0.5) / 0.5
    padded = np.zeros((img_c, img_h, img_w), dtype=np.float32)
    padded[:, :, :resized_w] = resized
    valid_ratio = min(1.0, float(resized_w / img_w))
    return torch.from_numpy(padded).unsqueeze(0), valid_ratio


def ctc_greedy_decode(logits: Tensor, characters: list[str]) -> list[tuple[str, float]]:
    probs = torch.softmax(logits, dim=-1)
    max_probs, indices = probs.max(dim=-1)
    results = []
    for batch_index in range(indices.shape[0]):
        text_chars = []
        confs = []
        prev_idx = None
        for idx, prob in zip(indices[batch_index].tolist(), max_probs[batch_index].tolist()):
            if idx == 0:
                prev_idx = idx
                continue
            if idx == prev_idx:
                continue
            prev_idx = idx
            if idx < len(characters):
                text_chars.append(characters[idx])
                confs.append(prob)
        text = ''.join(text_chars)
        score = float(np.mean(confs)) if confs else 0.0
        results.append((text, score))
    return results


def sort_text_boxes(boxes: np.ndarray) -> list[np.ndarray]:
    boxes = sorted([box for box in boxes], key=lambda box: (box[0][1], box[0][0]))
    for i in range(len(boxes) - 1):
        if abs(boxes[i + 1][0][1] - boxes[i][0][1]) < 10 and boxes[i + 1][0][0] < boxes[i][0][0]:
            boxes[i], boxes[i + 1] = boxes[i + 1], boxes[i]
    return boxes


def get_rotate_crop_image(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = points.astype(np.float32)
    crop_w = int(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])))
    crop_h = int(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])))
    crop_w = max(crop_w, 1)
    crop_h = max(crop_h, 1)
    pts_std = np.float32([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]])
    matrix = cv2.getPerspectiveTransform(points, pts_std)
    dst = cv2.warpPerspective(image, matrix, (crop_w, crop_h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if dst.shape[0] / max(dst.shape[1], 1) >= 1.5:
        dst = np.rot90(dst)
    return dst


def polygon_to_bounds(box: np.ndarray) -> dict[str, float]:
    xs = box[:, 0]
    ys = box[:, 1]
    left = float(xs.min())
    right = float(xs.max())
    top = float(ys.min())
    bottom = float(ys.max())
    width = max(right - left, 1.0)
    height = max(bottom - top, 1.0)
    return {
        'left': left,
        'right': right,
        'top': top,
        'bottom': bottom,
        'width': width,
        'height': height,
        'center_x': left + width / 2.0,
        'center_y': top + height / 2.0,
    }


def join_paragraph_text(lines: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for line in lines:
        text = line['text'].strip()
        if not text:
            continue
        if not parts:
            parts.append(text)
            continue
        if parts[-1].endswith('-') and text:
            parts[-1] = parts[-1][:-1] + text.lstrip()
        else:
            parts.append(text)
    return ' '.join(parts).strip()


def build_paragraphs(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not detections:
        return []

    line_items: list[dict[str, Any]] = []
    for index, item in enumerate(detections):
        box = np.asarray(item['box'], dtype=np.float32)
        bounds = polygon_to_bounds(box)
        line_items.append({
            'index': index,
            'box': item['box'],
            'text': item['text'],
            'raw_text': item.get('raw_text'),
            'score': item['score'],
            **bounds,
        })

    paragraphs: list[list[dict[str, Any]]] = [[line_items[0]]]
    for line in line_items[1:]:
        prev = paragraphs[-1][-1]
        top_delta = line['top'] - prev['top']
        left_delta = abs(line['left'] - prev['left'])
        height_limit = max(prev['height'], line['height']) * 0.95 + 8.0
        indent_limit = max(48.0, min(prev['height'], line['height']) * 1.2)
        same_paragraph = top_delta <= height_limit and left_delta <= indent_limit
        if same_paragraph:
            paragraphs[-1].append(line)
        else:
            paragraphs.append([line])

    merged: list[dict[str, Any]] = []
    for paragraph_index, paragraph_lines in enumerate(paragraphs):
        left = min(line['left'] for line in paragraph_lines)
        right = max(line['right'] for line in paragraph_lines)
        top = min(line['top'] for line in paragraph_lines)
        bottom = max(line['bottom'] for line in paragraph_lines)
        text = join_paragraph_text(paragraph_lines)
        raw_text = join_paragraph_text([
            {**line, 'text': (line['raw_text'] if line.get('raw_text') is not None else line['text'])}
            for line in paragraph_lines
        ])
        merged.append({
            'paragraph_index': paragraph_index,
            'line_indices': [line['index'] for line in paragraph_lines],
            'box': [
                [int(round(left)), int(round(top))],
                [int(round(right)), int(round(top))],
                [int(round(right)), int(round(bottom))],
                [int(round(left)), int(round(bottom))],
            ],
            'text': text,
            'raw_text': raw_text,
            'score': float(np.mean([line['score'] for line in paragraph_lines])),
            'line_count': len(paragraph_lines),
        })
    return merged


@dataclass
class RecognitionPrediction:
    text: str
    score: float
    raw_text: str | None = None
    box: list[list[int]] | None = None


class RecognitionPredictor:
    def __init__(self, model: nn.Module, character_dict_path: str | Path, device: str | torch.device = 'cpu', image_shape: tuple[int, int, int] = (3, 48, 320), dynamic_width: bool = True, postprocess_text: bool = True) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.characters = load_character_list(character_dict_path)
        self.image_shape = image_shape
        self.dynamic_width = dynamic_width
        self.postprocess_text = postprocess_text

    def predict_crops(self, crops: list[np.ndarray]) -> list[RecognitionPrediction]:
        results = []
        for crop in crops:
            tensor, _ = preprocess_recognition_image(crop, image_shape=self.image_shape, dynamic_width=self.dynamic_width)
            tensor = tensor.to(self.device)
            with torch.inference_mode():
                logits = self.model(tensor)
            raw_text, score = ctc_greedy_decode(logits, self.characters)[0]
            text = postprocess_recognition_text(raw_text) if self.postprocess_text else raw_text
            results.append(RecognitionPrediction(text=text, score=score, raw_text=raw_text))
        return results


class OCRPipeline:
    def __init__(self, det_model: nn.Module, rec_model: nn.Module, character_dict_path: str | Path, device: str | torch.device = 'cpu', rec_image_shape: tuple[int, int, int] = (3, 48, 320), rec_dynamic_width: bool = True, postprocess_text: bool = True) -> None:
        self.detector = DetectionPredictor(det_model, device=device)
        self.recognizer = RecognitionPredictor(
            rec_model,
            character_dict_path=character_dict_path,
            device=device,
            image_shape=rec_image_shape,
            dynamic_width=rec_dynamic_width,
            postprocess_text=postprocess_text,
        )

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        det_output = self.detector.predict(image)
        ordered_boxes = sort_text_boxes(det_output.boxes)
        crops = [get_rotate_crop_image(image, box.astype(np.float32)) for box in ordered_boxes]
        rec_results = self.recognizer.predict_crops(crops)
        merged = []
        for box, rec in zip(ordered_boxes, rec_results):
            merged.append({'box': box.tolist(), 'text': rec.text, 'raw_text': rec.raw_text, 'score': rec.score})
        paragraphs = build_paragraphs(merged)
        full_text = '\n\n'.join(paragraph['text'] for paragraph in paragraphs if paragraph['text'])
        raw_full_text = '\n\n'.join(paragraph['raw_text'] for paragraph in paragraphs if paragraph['raw_text'])
        vis = draw_text_boxes(image, np.array(ordered_boxes))
        return {
            'detections': merged,
            'paragraphs': paragraphs,
            'full_text': full_text,
            'raw_full_text': raw_full_text,
            'visualization': vis,
        }


def load_model_config(config_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding='utf-8'))
