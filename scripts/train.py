# -*- coding: utf-8 -*-
"""训练脚本。

默认参数等价于命令行：
    yolo detect train data=data/power.yaml model=models/yolov8n.pt epochs=100 imgsz=640 batch=16

第一次想快速验证链路，用演示数据（2 个 epoch 几十秒就能跑完）：
    python scripts/train.py --data data/demo.yaml --epochs 2 --imgsz 320 --batch 2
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
    p = argparse.ArgumentParser(description="YOLOv8 训练")
    p.add_argument("--data", default=str(BASE_DIR / "data" / "power.yaml"))
    p.add_argument("--model", default=str(BASE_DIR / "models" / "yolov8n.pt"),
                   help="预训练权重，n/s/m/l/x 任选；也可以填 yolov8n.yaml 从零开始")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="", help="cpu / 0 / 留空自动")
    p.add_argument("--workers", type=int, default=4, help="Windows 上玄学报错时改成 0")
    p.add_argument("--project", default=str(BASE_DIR / "runs"))
    p.add_argument("--name", default="train")
    p.add_argument("--resume", action="store_true", help="从上次中断处继续训练")
    return p.parse_args()


def resolve_data_yaml(path: Path) -> Path:
    """把数据集 yaml 变成绝对路径版本。

    坑：ultralytics 会把 yaml 里的相对 path 解析到全局 datasets_dir（默认 ~/datasets），
    不是相对 yaml 文件，所以这里先改写一份再交给 ultralytics。
    """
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
        raise SystemExit(
            "[错误] 数据集配置不存在：{}\n"
            "提示：先用 python tools/make_demo_dataset.py 生成演示数据，\n"
            "      或按 README 准备好自己的数据集后修改 data/power.yaml".format(data_path)
        )

    resolved = resolve_data_yaml(data_path)
    cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    print("数据集根目录：", cfg.get("path"))
    print("类别：", cfg.get("names"))
    if not Path(cfg["path"]).exists():
        raise SystemExit("[错误] 数据集目录不存在：{}".format(cfg["path"]))

    model = YOLO(args.model)
    model.train(
        data=str(resolved),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if best.exists():
        print("\n训练完成，最佳权重：", best)
        print("复制到 models/ 下即可用于推理和系统。")


if __name__ == "__main__":
    main()
