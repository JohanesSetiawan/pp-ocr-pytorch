from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyclipper
import torch
from shapely.geometry import Polygon
from torch import Tensor, nn

from ..common import load_model_weights
from .mobile import PPOCRV5MobileDetModel
from .server import PPOCRV5ServerDetModel

OFFICIAL_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
OFFICIAL_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def build_detection_model(model_type: str) -> nn.Module:
    model_type = model_type.lower()
    if model_type in {"pp_ocrv5_mobile_det", "mobile_det", "mobile"}:
        return PPOCRV5MobileDetModel()
    if model_type in {"pp_ocrv5_server_det", "server_det", "server"}:
        return PPOCRV5ServerDetModel()
    raise ValueError(f"Unsupported detection model type: {model_type}")


def infer_model_type_from_weights(weights_path: str | Path) -> str:
    name = Path(weights_path).name.lower()
    if "mobile_det" in name:
        return "pp_ocrv5_mobile_det"
    if "server_det" in name:
        return "pp_ocrv5_server_det"
    raise ValueError(f"Unable to infer detection model type from weights name: {weights_path}")


def load_detection_model(weights_path: str | Path, model_type: str | None = None, device: str | torch.device = "cpu") -> nn.Module:
    if model_type is None:
        model_type = infer_model_type_from_weights(weights_path)
    model = build_detection_model(model_type)
    load_model_weights(model, weights_path=weights_path, device=device)
    model.to(device)
    model.eval()
    return model


def _resize_long(image: np.ndarray, resize_long: int = 960) -> tuple[np.ndarray, np.ndarray]:
    src_h, src_w = image.shape[:2]
    ratio = float(resize_long) / max(src_h, src_w)
    resize_h = int(src_h * ratio)
    resize_w = int(src_w * ratio)
    max_stride = 128
    resize_h = (resize_h + max_stride - 1) // max_stride * max_stride
    resize_w = (resize_w + max_stride - 1) // max_stride * max_stride
    resized = cv2.resize(image, (int(resize_w), int(resize_h)))
    ratio_h = resize_h / float(src_h)
    ratio_w = resize_w / float(src_w)
    shape = np.array([src_h, src_w, ratio_h, ratio_w], dtype=np.float32)
    return resized, shape


def preprocess_detection_image(image_or_path: str | Path | np.ndarray) -> tuple[Tensor, np.ndarray, np.ndarray]:
    if isinstance(image_or_path, (str, Path)):
        image = cv2.imread(str(image_or_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to load image: {image_or_path}")
    else:
        image = image_or_path.copy()
    resized, shape = _resize_long(image)
    normalized = (resized.astype(np.float32) / 255.0 - OFFICIAL_DET_MEAN) / OFFICIAL_DET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0)
    return tensor, shape, image


class DBPostProcess:
    def __init__(self, thresh: float = 0.3, box_thresh: float = 0.6, max_candidates: int = 1000, unclip_ratio: float = 1.5) -> None:
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = 3

    def get_mini_boxes(self, contour: np.ndarray) -> tuple[list[np.ndarray], float]:
        bounding_box = cv2.minAreaRect(contour)
        points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
        if points[1][1] > points[0][1]:
            index_1, index_4 = 0, 1
        else:
            index_1, index_4 = 1, 0
        if points[3][1] > points[2][1]:
            index_2, index_3 = 2, 3
        else:
            index_2, index_3 = 3, 2
        box = [points[index_1], points[index_2], points[index_3], points[index_4]]
        return box, min(bounding_box[1])

    def box_score_fast(self, bitmap: np.ndarray, box: np.ndarray) -> float:
        height, width = bitmap.shape[:2]
        box = box.copy()
        xmin = np.clip(np.floor(box[:, 0].min()).astype(np.int32), 0, width - 1)
        xmax = np.clip(np.ceil(box[:, 0].max()).astype(np.int32), 0, width - 1)
        ymin = np.clip(np.floor(box[:, 1].min()).astype(np.int32), 0, height - 1)
        ymax = np.clip(np.ceil(box[:, 1].max()).astype(np.int32), 0, height - 1)
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] = box[:, 0] - xmin
        box[:, 1] = box[:, 1] - ymin
        cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
        return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

    def unclip(self, box: np.ndarray) -> list[np.ndarray]:
        poly = Polygon(box)
        distance = poly.area * self.unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        return offset.Execute(distance)

    def boxes_from_bitmap(self, pred: np.ndarray, bitmap: np.ndarray, dest_width: int, dest_height: int) -> tuple[np.ndarray, list[float]]:
        contours_info = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
        num_contours = min(len(contours), self.max_candidates)
        height, width = bitmap.shape
        boxes = []
        scores = []
        for contour in contours[:num_contours]:
            points, sside = self.get_mini_boxes(contour)
            if sside < self.min_size:
                continue
            points = np.array(points)
            score = self.box_score_fast(pred, points.reshape(-1, 2))
            if score < self.box_thresh:
                continue
            box = self.unclip(points)
            if len(box) != 1:
                continue
            box = np.array(box).reshape(-1, 1, 2)
            box, sside = self.get_mini_boxes(box)
            if sside < self.min_size + 2:
                continue
            box = np.array(box)
            box[:, 0] = np.clip(np.round(box[:, 0] / width * dest_width), 0, dest_width)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * dest_height), 0, dest_height)
            boxes.append(box.astype(np.int32))
            scores.append(float(score))
        return np.array(boxes, dtype=np.int32), scores

    def __call__(self, maps: Tensor | np.ndarray, shape_list: np.ndarray) -> list[dict[str, Any]]:
        pred = maps.detach().cpu().numpy() if isinstance(maps, Tensor) else maps
        pred = pred[:, 0, :, :]
        segmentation = pred > self.thresh
        boxes_batch = []
        for batch_index in range(pred.shape[0]):
            src_h, src_w, _, _ = shape_list[batch_index]
            boxes, _ = self.boxes_from_bitmap(pred[batch_index], segmentation[batch_index], int(src_w), int(src_h))
            boxes_batch.append({"points": boxes})
        return boxes_batch


def draw_text_boxes(image: np.ndarray, boxes: np.ndarray, color: tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    canvas = image.copy()
    for box in boxes:
        cv2.polylines(canvas, [box.astype(np.int32)], isClosed=True, color=color, thickness=thickness)
    return canvas


@dataclass
class DetectionOutput:
    maps: np.ndarray
    boxes: np.ndarray
    shape: np.ndarray


class DetectionPredictor:
    def __init__(self, model: nn.Module, device: str | torch.device = "cpu", postprocess: DBPostProcess | None = None) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.postprocess = postprocess or DBPostProcess()

    def predict(self, image_or_path: str | Path | np.ndarray) -> DetectionOutput:
        image_tensor, shape, _ = preprocess_detection_image(image_or_path)
        image_tensor = image_tensor.to(self.device)
        with torch.inference_mode():
            outputs = self.model(image_tensor)
        maps = outputs["maps"]
        boxes = self.postprocess(maps, np.expand_dims(shape, axis=0))[0]["points"]
        return DetectionOutput(maps=maps.detach().cpu().numpy(), boxes=boxes, shape=shape)


def load_model_config(config_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))
