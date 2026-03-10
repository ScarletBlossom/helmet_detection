from __future__ import annotations

import argparse

from ultralytics import YOLO


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO11 model to ONNX")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.export(format="onnx", imgsz=args.imgsz)
