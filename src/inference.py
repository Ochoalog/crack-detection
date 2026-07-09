from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

DEFAULT_MODEL_PATH = Path("runs/segment/train-3/weights/best.pt")


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    resolved = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Modelo nao encontrado em: {resolved}")
    return resolved


@lru_cache(maxsize=1)
def load_model(model_path: str | Path | None = None) -> YOLO:
    resolved = resolve_model_path(model_path)
    return YOLO(str(resolved))


def _to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _encode_image(image: np.ndarray) -> str:
    rgb_image = Image.fromarray(image)
    buffer = BytesIO()
    rgb_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _extract_segments(result) -> list[list[list[float]]]:
    if result.masks is None or result.masks.xy is None:
        return []

    segments: list[list[list[float]]] = []
    for polygon in result.masks.xy:
        points = [[float(x), float(y)] for x, y in polygon.tolist()]
        segments.append(points)
    return segments


def _extract_boxes(result) -> list[dict[str, float | int]]:
    boxes = []
    if result.boxes is None:
        return boxes

    xyxy = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for bbox, confidence, class_id in zip(xyxy, confidences, classes):
        x1, y1, x2, y2 = bbox.tolist()
        boxes.append(
            {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "confidence": float(confidence),
                "class_id": int(class_id),
            }
        )

    return boxes


def predict_image(
    image_bytes: bytes,
    confidence: float = 0.25,
    include_annotated_base64: bool = True,
    model_path: str | Path | None = None,
) -> dict:
    model = load_model(model_path)

    with NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(image_bytes)
        image_path = tmp.name

    try:
        results = model.predict(source=image_path, conf=confidence, verbose=False)
        result = results[0]

        annotated_rgb = _to_rgb(result.plot())
        segments = _extract_segments(result)
        boxes = _extract_boxes(result)
    finally:
        if os.path.exists(image_path):
            os.unlink(image_path)

    response = {
        "model_path": str(resolve_model_path(model_path)),
        "confidence_threshold": confidence,
        "image_shape": {
            "height": int(annotated_rgb.shape[0]),
            "width": int(annotated_rgb.shape[1]),
            "channels": int(annotated_rgb.shape[2]),
        },
        "crack_count": len(boxes),
        "detections": boxes,
        "segments": segments,
        "annotated_image": annotated_rgb,
    }

    if include_annotated_base64:
        response["annotated_image_base64"] = _encode_image(annotated_rgb)

    return response