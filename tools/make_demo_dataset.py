# -*- coding: utf-8 -*-
"""生成一份「合成」演示数据集（8 张图），用来在 1 分钟内验证训练链路是否打通。

注意：这些图是程序画出来的矩形，不是真实缺陷，只能证明代码能跑，
不能用来写论文指标。真实数据准备好后请改 data/power.yaml。

用法：
    python tools/make_demo_dataset.py
    python scripts/train.py --data data/demo.yaml --epochs 2 --imgsz 320 --batch 2
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "datasets" / "demo"
SIZE = 512


def make_split(split, count, seed):
    rng = random.Random(seed)
    img_dir = OUT_DIR / "images" / split
    lbl_dir = OUT_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        bg = rng.randint(140, 210)
        img = np.full((SIZE, SIZE, 3), bg, dtype=np.uint8)
        noise = np.random.randint(0, 25, (SIZE, SIZE, 3), dtype=np.uint8)
        img = cv2.add(img, noise)

        lines = []
        for _ in range(rng.randint(1, 2)):
            w = rng.randint(50, 130)
            h = rng.randint(40, 110)
            x = rng.randint(5, SIZE - w - 5)
            y = rng.randint(5, SIZE - h - 5)
            color = (rng.randint(0, 70), rng.randint(0, 70), rng.randint(190, 255))
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
            cx = (x + w / 2) / SIZE
            cy = (y + h / 2) / SIZE
            lines.append("0 {:.6f} {:.6f} {:.6f} {:.6f}".format(cx, cy, w / SIZE, h / SIZE))

        name = "demo_{:03d}".format(i)
        cv2.imwrite(str(img_dir / (name + ".jpg")), img)
        (lbl_dir / (name + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    print("{}: {} 张".format(split, count))


def main():
    make_split("train", 6, seed=0)
    make_split("val", 2, seed=1)

    yaml_path = BASE_DIR / "data" / "demo.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        "path: datasets/demo\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: defect\n",
        encoding="utf-8",
    )

    print("\n数据集目录：", OUT_DIR)
    print("配置文件：", yaml_path)
    print("\n下一步：")
    print("  python scripts/train.py --data data/demo.yaml --epochs 2 --imgsz 320 --batch 2")


if __name__ == "__main__":
    main()
