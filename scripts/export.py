# -*- coding: utf-8 -*-
"""导出模型：ONNX / TensorRT / OpenVINO 等，用于部署或答辩演示。

    python scripts/export.py --format onnx
"""
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 模型导出")
    p.add_argument("--weights", default=str(BASE_DIR / "models" / "yolov8n.pt"))
    p.add_argument("--format", default="onnx", help="onnx / engine / openvino / tflite ...")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    out = model.export(format=args.format, imgsz=args.imgsz, opset=args.opset)
    print("导出完成：", out)


if __name__ == "__main__":
    main()
