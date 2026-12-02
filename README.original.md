# YOLOv8 输电线路缺陷检测 · 起步项目

毕业设计「基于改进 YOLOv8 的输电线路缺陷检测」的**算法侧**起步工程：
环境自检 → 单图推理 → 合成数据训练 → 评估，全部脚本都能在 PyCharm 里**右键直接运行**，不用记命令。

> 这是「跑模型」的项目；带界面的完整系统在另一个目录
> `..\transmission-line-defect-system`。先用本项目把环境和训练跑通，再往系统里填模型。

---

## 目录结构

```
yolov8-power-defect/
├── check_env.py             环境自检（第一个跑的脚本）
├── requirements.txt
├── models/yolov8n.pt        预训练权重（已放好，开箱可用）
├── assets/demo.jpg          示例图片
├── data/
│   ├── power.yaml           你的数据集配置（模板，含注释）
│   └── demo.yaml            演示数据集配置（自动生成）
├── datasets/                数据放这里（README 有格式说明）
├── scripts/
│   ├── predict.py           推理
│   ├── train.py             训练
│   ├── val.py               评估
│   └── export.py            导出 ONNX 等
├── tools/
│   └── make_demo_dataset.py 生成合成演示数据
├── runs/                    训练输出（自动生成）
└── outputs/                 推理结果图（自动生成）
```

---

## 一、PyCharm 打开步骤

1. **File → Open**，选中 `yolov8-power-defect` 文件夹（不是里面的 `.py`），点 OK。
2. **右下角 → Add Interpreter → 已存在的解释器**，选：
   `C:\Users\27096\AppData\Local\Programs\Python\Python313\python.exe`
   （这台机器上的依赖已经装好了，选它就能直接用）
3. 如果提示缺包，打开 PyCharm 底部 **Terminal** 执行：
   ```bash
   pip install -r requirements.txt
   ```
   装得慢就加镜像：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

> 本项目所有路径都按「文件所在位置」计算，**不用改 PyCharm 的工作目录**，在哪个目录运行都不会找不到文件。

---

## 二、三步验证（建议按顺序）

### 第 1 步：环境自检

右键 `check_env.py` → **Run**。

期望看到：

```
[PASS] 环境自检通过，可以运行 scripts/predict.py
```

同时会显示 Python 版本、torch/CUDA、显卡型号、显存、ultralytics 版本。**把这段输出留着，写论文「实验环境」那一节要用。**

### 第 2 步：跑通推理

右键 `scripts/predict.py` → **Run**。

期望在控制台看到类似：

```
--- demo.jpg ---
  bus            conf=0.873  xyxy=(22, 231, 804, 756)
  person         conf=0.866  xyxy=(48, 398, 245, 902)
  ...
完成，总用时 0.9s
```

结果图保存在 `outputs/demo_pred.jpg`，打开看一眼，框画对了就说明**推理链路完全通了**。

> 这里用的是官方 `yolov8n.pt`，它认的是 COCO 的 80 类（人、车、狗…），
> 只是证明环境没问题；真正的缺陷检测要换成你自己训练的 `best.pt`。

### 第 3 步（可选）：跑通训练链路

合成 8 张图 → 训练 2 个 epoch → 生成权重，全部 1 分钟内完成：

```bash
python tools/make_demo_dataset.py
python scripts/train.py --data data/demo.yaml --epochs 2 --imgsz 320 --batch 2
```

或者在 PyCharm 里：右键 `tools/make_demo_dataset.py` → Run，再右键 `scripts/train.py` →
**Modify Run Configuration → Parameters** 填：
`--data data/demo.yaml --epochs 2 --imgsz 320 --batch 2` → Run。

跑完会生成 `runs/train/weights/best.pt`，并在控制台打印最终 mAP 表格。
**注意：合成数据只是验证代码，指标没有任何参考价值。**

---

## 三、换成自己的数据

1. 按 `datasets/README.md` 的格式准备好数据，放到 `datasets/power/`；
2. 打开 `data/power.yaml`，把 `names` 改成你的缺陷类别（顺序必须和标注时一致，
   建议英文或拼音）；
3. 训练：
   ```bash
   python scripts/train.py --data data/power.yaml --epochs 100 --imgsz 640 --batch 16 --name exp1
   ```
4. 评估：
   ```bash
   python scripts/val.py --weights runs/exp1/weights/best.pt --data data/power.yaml
   ```
5. 把 `best.pt` 复制到 `models/`，改 `predict.py` 的 `--weights` 就能看效果；
   也可以直接复制到系统项目 `transmission-line-defect-system/models/` 里用界面检测。

---

## 四、常用参数

`scripts/train.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | `data/power.yaml` | 数据集配置 |
| `--model` | `models/yolov8n.pt` | 预训练权重，可选 `yolov8s/m/l`；写 `yolov8n.yaml` 表示从零训练 |
| `--epochs` | 100 | 训练轮数 |
| `--imgsz` | 640 | 输入尺寸 |
| `--batch` | 16 | 显存不够就调小（8 / 4） |
| `--device` | 自动 | `cpu` 或 `0` |
| `--workers` | 4 | Windows 上遇到 DataLoader 报错就改成 `0` |
| `--name` | train | 输出目录名，`runs/<name>/` |
| `--resume` | 无 | 断点续训 |

`--name` 建议每次实验换一个（`exp1`、`cbam`、`p2+wIoU`），`runs/` 下就会并排保留，
**以后写论文做对比实验、消融实验全靠这些目录**。

---

## 五、常见问题

| 现象 | 原因 / 解决 |
|---|---|
| PyCharm 里报 `No module named 'ultralytics'` | 解释器选错了。Settings → Project → Python Interpreter 选 `Python313` |
| 控制台中文乱码 | 脚本已把 stdout 设成 UTF-8；若仍乱码，在 PyCharm 的 Run Configuration 里勾选 *Emulate terminal in output console* |
| `OSError [WinError 1114] c10.dll` | 同一进程里 PyQt5 比 torch 先加载。本项目没有 PyQt5，不会触发；以后写界面脚本时记得先 `import torch` |
| `NotImplementedError: torchvision::nms ... CUDA` | torch 与 torchvision 版本不匹配，见系统项目 README 里那条命令 |
| 训练报 `CUDA out of memory` | `--batch 4`，或 `--imgsz 512`，或换 `yolov8n` |
| Windows 上 DataLoader 卡住 / 报错 | `--workers 0` |
| 训练很慢 | 确认 `check_env.py` 里 GPU 可用；CPU 训练 YOLOv8n 也能跑，但 100 epoch 要几小时 |
| `AssertionError: train: No labels found` | 标签目录缺失或文件名和图片不一致，或标签不是 YOLO 格式 |

---

## 六、和毕业设计的对应关系

| 阶段 | 用这个项目做什么 |
|---|---|
| 开题 | 跑通 `predict.py`，证明方案可行 |
| 基线实验 | `train.py` 训练官方 YOLOv8n，记下 mAP 作为 baseline |
| 改进实验 | 改 ultralytics 源码 / 模型 yaml，再跑 `train.py --name cbam` 等 |
| 消融实验 | 每加一个模块跑一次，`runs/` 下横向对比 |
| 对比实验 | 换 `--model yolov5su.pt`、`yolov8s.pt` 等，记录 mAP 和 FPS |
| 系统 | 把 `best.pt` 给 `transmission-line-defect-system` |

> 提示：每次训练都会在 `runs/<name>/` 下存 `results.csv`（逐 epoch 的 loss 和 mAP），
> 这就是论文里画收敛曲线、做表格的原始数据，别删。
