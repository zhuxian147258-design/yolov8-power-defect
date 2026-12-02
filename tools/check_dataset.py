# -*- coding: utf-8 -*-
"""数据集体检：类别分布 / 目标尺寸 / 标签合法性 / 重复图片 / 缺失标签。

用法：
    python tools/check_dataset.py --root datasets/power
    python tools/check_dataset.py --root "C:/Users/27096/Desktop/T_铁塔输电线销子数据集/extracted/yoloDt_销子缺陷数据集"

支持两种结构：
    标准：root/train/{images,labels}  root/valid/{images,labels}
    单一：root/{images,labels}
"""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def dhash(img, size=8):
    """感知哈希：对轻微变化的帧也敏感，用来找近重复图。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return "".join("1" if b else "0" for b in diff.flatten())


def find_splits(root: Path):
    splits = {}
    if (root / "images").is_dir():
        splits["all"] = (root / "images", root / "labels")
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "images").is_dir():
            splits[d.name] = (d / "images", d / "labels")
    return splits


def analyze_split(name, img_dir: Path, lbl_dir: Path):
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    stat = {
        "name": name,
        "images": len(images),
        "missing_label": 0,
        "empty_label": 0,
        "bad_lines": [],
        "out_of_range": 0,
        "unreadable": 0,
        "class_count": Counter(),
        "class_images": Counter(),
        "w": [],
        "h": [],
        "pw": [],
        "ph": [],
        "resolutions": Counter(),
        "md5": defaultdict(list),
        "dhash": defaultdict(list),
    }

    for p in images:
        raw = p.read_bytes()
        stat["md5"][hashlib.md5(raw).hexdigest()].append(p.name)

        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            stat["unreadable"] += 1
            H = W = 0
        else:
            H, W = img.shape[:2]
            stat["resolutions"]["{}x{}".format(W, H)] += 1
            stat["dhash"][dhash(img)].append(p.name)

        lbl = lbl_dir / (p.stem + ".txt")
        if not lbl.exists():
            stat["missing_label"] += 1
            continue
        lines = [l.strip() for l in lbl.read_text(encoding="utf-8", errors="ignore").splitlines()]
        lines = [l for l in lines if l]
        if not lines:
            stat["empty_label"] += 1
            continue

        seen = set()
        for no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) < 5:
                stat["bad_lines"].append((p.name, no, line))
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                stat["bad_lines"].append((p.name, no, line))
                continue
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                stat["out_of_range"] += 1
                continue
            stat["class_count"][cls] += 1
            seen.add(cls)
            stat["w"].append(w)
            stat["h"].append(h)
            if W:
                stat["pw"].append(w * W)
                stat["ph"].append(h * H)
        for c in seen:
            stat["class_images"][c] += 1

    stat["dup_md5"] = {k: v for k, v in stat["md5"].items() if len(v) > 1}
    stat["dup_dhash"] = {k: v for k, v in stat["dhash"].items() if len(v) > 1}
    return stat


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def report(stat, names):
    total_inst = sum(stat["class_count"].values())
    print("\n" + "=" * 66)
    print("划分：{}".format(stat["name"]))
    print("=" * 66)
    print("图片数        : {}".format(stat["images"]))
    print("标注实例数    : {}".format(total_inst))
    print("缺失标签      : {}".format(stat["missing_label"]))
    print("空标签(纯背景): {}".format(stat["empty_label"]))
    print("无法读取的图  : {}".format(stat["unreadable"]))
    print("非法标注行    : {}".format(len(stat["bad_lines"])))
    print("越界框        : {}".format(stat["out_of_range"]))

    if stat["class_count"]:
        print("\n类别分布（按实例数）：")
        for cid, cnt in sorted(stat["class_count"].items()):
            cname = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
            print("  {:<6s} {:>6d}  {:>5.1f}%   出现在 {:>4d} 张图中".format(
                cname, cnt, pct(cnt, total_inst), stat["class_images"].get(cid, 0)))

    if stat["w"]:
        w = np.array(stat["w"])
        h = np.array(stat["h"])
        print("\n归一化框尺寸: 宽 中位数 {:.3f}  高 中位数 {:.3f}".format(float(np.median(w)), float(np.median(h))))
        if stat["pw"]:
            pw = np.array(stat["pw"])
            ph = np.array(stat["ph"])
            print("像素框尺寸  : 宽 中位数 {:.0f}px  高 中位数 {:.0f}px".format(
                float(np.median(pw)), float(np.median(ph))))
            tiny = int((pw < 16).sum() + (ph < 16).sum())
            print("极小的边    : {} 个（宽或高 < 16px，属于小目标）".format(tiny))

    if stat["resolutions"]:
        top = stat["resolutions"].most_common(3)
        print("分辨率 Top3  : " + ", ".join("{}×{}".format(k, v) for k, v in top))

    dup_md5 = stat["dup_md5"]
    dup_dh = stat["dup_dhash"]
    n_dup_md5 = sum(len(v) - 1 for v in dup_md5.values())
    n_dup_dh = sum(len(v) - 1 for v in dup_dh.values())
    print("\n完全重复图（MD5）: {} 组，多余 {} 张".format(len(dup_md5), n_dup_md5))
    print("近似重复图(dHash): {} 组，多余 {} 张".format(len(dup_dh), n_dup_dh))
    if dup_dh:
        print("  最大的几组近重复：")
        for k, v in sorted(dup_dh.items(), key=lambda kv: -len(kv[1]))[:3]:
            print("    {} 张：{}".format(len(v), ", ".join(v[:6]) + (" ..." if len(v) > 6 else "")))

    if stat["bad_lines"]:
        print("\n非法标注示例（前 5 条）：")
        for f, no, line in stat["bad_lines"][:5]:
            print("  {}:{}  {}".format(f, no, line))

    return {"instances": total_inst, "dup_md5": n_dup_md5, "dup_dh": n_dup_dh}


def load_names(root: Path):
    yaml_path = root / "dataset.yaml"
    if not yaml_path.exists():
        yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        return {}
    import yaml

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8", errors="ignore")) or {}
    names = cfg.get("names") or {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    return names


def main():
    parser = argparse.ArgumentParser(description="YOLO 数据集体检")
    parser.add_argument("--root", default="datasets/power", help="数据集根目录")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise SystemExit("[错误] 目录不存在：{}".format(root))

    names = load_names(root)
    splits = find_splits(root)
    if not splits:
        raise SystemExit("[错误] 没找到 images/labels 结构，检查目录：{}".format(root))

    print("数据集根目录：", root)
    print("类别映射：", names)
    print("检测到划分：", ", ".join(splits.keys()))

    total = {"instances": 0, "dup_md5": 0, "dup_dh": 0}
    for name, (img_dir, lbl_dir) in splits.items():
        stat = analyze_split(name, img_dir, lbl_dir)
        r = report(stat, names)
        for k in total:
            total[k] += r[k]

    print("\n" + "=" * 66)
    print("总体")
    print("=" * 66)
    print("实例总数：{}   完全重复图：{} 张   近重复图：{} 张".format(
        total["instances"], total["dup_md5"], total["dup_dh"]))
    if "test" not in splits:
        print("[提示] 没有 test 划分，建议按 7:2:1 重新划分（同一场景不要跨集）")


if __name__ == "__main__":
    main()
