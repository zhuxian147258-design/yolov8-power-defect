# -*- coding: utf-8 -*-
"""推理脚本：默认检测 assets/demo.jpg，在 PyCharm 里直接右键 Run 就能看到结果。

想换图片：Run -> Edit Configurations -> Parameters 填
    --source 你的图片路径.jpg
或改命令行：
    python scripts/predict.py --source test.jpg
"""
import argparse
import sys
import time
from pathlib import Path

from ultralytics import YOLO

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 推理")
    parser.add_argument("--weights", default=str(BASE_DIR / "models" / "yolov8n.pt"),
                        help="权重文件，默认 models/yolov8n.pt")
    parser.add_argument("--source", default=str(BASE_DIR / "assets" / "demo.jpg"),
                        help="图片 / 文件夹 / 视频 / 摄像头(0)")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS 的 IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--device", default="", help="cpu / 0 / 留空自动")
    parser.add_argument("--save-dir", default=str(BASE_DIR / "outputs"), help="结果图保存目录")
    return parser.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit("[错误] 找不到权重：{}\n请把训练好的 .pt 放进 models/ 目录".format(weights))

    if args.source not in ("0", "camera") and not Path(args.source).exists():
        raise SystemExit("[错误] 找不到输入：{}".format(args.source))

    print("权重：", weights)
    print("输入：", args.source)

    model = YOLO(str(weights))

    t0 = time.perf_counter()
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device or None,
        verbose=False,
    )
    cost = time.perf_counter() - t0

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem

    for i, r in enumerate(results):
        suffix = "" if len(results) == 1 else "_{}".format(i)
        save_path = out_dir / "{}{}_pred.jpg".format(stem, suffix)
        r.save(filename=str(save_path))

        print("\n--- {} ---".format(Path(r.path).name))
        if r.boxes is None or len(r.boxes) == 0:
            print("  未检测到目标（可尝试降低 --conf，例如 0.1）")
        else:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                name = r.names.get(cls_id, cls_id) if isinstance(r.names, dict) else cls_id
                xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
                print("  {:<14s} conf={:.3f}  xyxy={}".format(str(name), float(box.conf[0]), xyxy))
        print("  结果图：", save_path)

    print("\n完成，总用时 {:.2f}s".format(cost))


if __name__ == "__main__":
    main()
