# -*- coding: utf-8 -*-
"""验证/评估脚本：输出 mAP50、mAP50-95、精确率、召回率、每类指标。

    python scripts/val.py --weights runs/train/weights/best.pt
"""
import argparse
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 验证")
    p.add_argument("--data", default=str(BASE_DIR / "data" / "power.yaml"))
    p.add_argument("--weights", default=str(BASE_DIR / "models" / "yolov8n.pt"))
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="")
    return p.parse_args()


def resolve_data_yaml(path: Path) -> Path:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (BASE_DIR / root).resolve()
    cfg["path"] = str(root)

    resolved = BASE_DIR / "runs" / "data_resolved.yaml"
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return resolved


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit("[错误] 数据集配置不存在：{}".format(data_path))

    resolved = resolve_data_yaml(data_path)
    model = YOLO(args.weights)
    metrics = model.val(
        data=str(resolved),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        verbose=False,
    )

    print("\n========== 评估结果 ==========")
    print("mAP50   : {:.4f}".format(metrics.box.map50))
    print("mAP50-95: {:.4f}".format(metrics.box.map))
    print("precision: {:.4f}".format(metrics.box.mp))
    print("recall   : {:.4f}".format(metrics.box.mr))
    try:
        names = model.names
        per_class_map = metrics.box.maps  # 每个类别的 mAP50-95
        print("\n各类别 mAP50-95：")
        for i, m in enumerate(per_class_map):
            print("  {:<16s} {:.4f}".format(str(names.get(i, i)), float(m)))
    except Exception:
        pass


if __name__ == "__main__":
    main()
