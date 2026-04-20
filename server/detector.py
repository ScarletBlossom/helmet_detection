from __future__ import annotations

import base64
import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from .settings import AppConfig


@dataclass(slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]


class HelmetDetector:
    def __init__(self, config: AppConfig):
        self.config = config
        self.model = YOLO(config.model_path)

    @property
    def names(self) -> dict[int, str]:
        return self.model.names

    def predict_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        results = self.model.predict(
            source=image_bgr,
            imgsz=640,
            conf=self.config.conf,
            iou=self.config.iou,
            device=self.config.device,
            verbose=False,
        )
        result = results[0]
        detections: list[Detection] = []

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                conf = round(float(box.conf[0].item()), 4)
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=self.model.names[cls_id],
                        confidence=conf,
                        bbox=xyxy,
                    )
                )

        rendered = result.plot()
        ok, buffer = cv2.imencode(".jpg", rendered)
        if not ok:
            raise RuntimeError("Failed to encode result image.")
        rendered_bytes = buffer.tobytes()
        encoded = base64.b64encode(rendered_bytes).decode("utf-8")

        has_violation = any(d.class_name == "no_helmet" for d in detections)
        return {
            "model_path": self.config.model_path,
            "device": self.config.device,
            "has_violation": has_violation,
            "detections": [asdict(d) for d in detections],
            "result_image_base64": encoded,
            "result_image_bytes": rendered_bytes,
        }

    @staticmethod
    def decode_upload(content: bytes) -> np.ndarray:
        np_arr = np.frombuffer(content, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image bytes.")
        return image

    @staticmethod
    def save_image_bytes(content: bytes, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(content))
        img.save(target)
