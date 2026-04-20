from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.getenv("HELMET_MODEL_PATH", "best2.onnx")
DEFAULT_DEVICE = os.getenv("HELMET_DEVICE", "cpu")
DEFAULT_CONF = float(os.getenv("HELMET_CONF", "0.25"))
DEFAULT_IOU = float(os.getenv("HELMET_IOU", "0.45"))
RESULTS_DIR = ROOT_DIR / "runs" / "api_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class AppConfig:
    model_path: str = DEFAULT_MODEL
    device: str = DEFAULT_DEVICE
    conf: float = DEFAULT_CONF
    iou: float = DEFAULT_IOU
    save_results_dir: Path = RESULTS_DIR
