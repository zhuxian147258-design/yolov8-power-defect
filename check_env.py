# -*- coding: utf-8 -*-
"""环境自检：在 PyCharm 里右键 Run 即可，不需要任何参数。

检查顺序：Python 版本 -> torch/CUDA -> ultralytics -> 权重文件 -> 一次真实的 GPU 运算。
任何一项失败，先解决它，再往下走。
"""
import platform
import sys
import time
from pathlib import Path

# Windows 控制台默认 GBK，重设为 UTF-8 避免中文乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
ok = True


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


section("1. 基础信息")
print("Python :", sys.version.split()[0])
print("系统   :", platform.system(), platform.release(), platform.machine())
print("解释器 :", sys.executable)
print("项目根目录:", BASE_DIR)

section("2. PyTorch / CUDA")
try:
    import torch

    print("torch  :", torch.__version__)
    print("CUDA   :", torch.version.cuda or "无（CPU 版）")
    print("GPU 可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("显卡   :", props.name)
        print("显存   : %.1f GB" % (props.total_memory / 1024 ** 3))
        x = torch.randn(2048, 2048, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = x @ x
        torch.cuda.synchronize()
        print("GPU 矩阵乘测试: %.1f ms" % ((time.perf_counter() - t0) * 1000))
        del x, y
    else:
        print("[提示] 没检测到 GPU，训练会很慢；推理测试仍可继续。")
except Exception as exc:
    ok = False
    print("[FAIL] torch 导入失败：", exc)
    print("      常见原因：torch 与 torchvision 版本不匹配，或先导入 PyQt5 再导入 torch。")

section("3. ultralytics")
try:
    import ultralytics

    print("ultralytics:", ultralytics.__version__)
except Exception as exc:
    ok = False
    print("[FAIL] 未安装或导入失败：", exc)
    print("      执行：pip install ultralytics")

section("4. 权重与示例图")
weights = BASE_DIR / "models" / "yolov8n.pt"
demo = BASE_DIR / "assets" / "demo.jpg"
for path in (weights, demo):
    if path.exists():
        print("[OK]   {}  ({:.1f} MB)".format(path.relative_to(BASE_DIR), path.stat().st_size / 1024 ** 2))
    else:
        ok = False
        print("[MISS] {} 不存在".format(path.relative_to(BASE_DIR)))

section("5. 依赖包")
for name in ("cv2", "numpy", "yaml", "pandas", "openpyxl"):
    try:
        mod = __import__(name)
        print("[OK]   {:<9s} {}".format(name, getattr(mod, "__version__", "")))
    except Exception as exc:
        print("[WARN] {:<9s} {}".format(name, exc))

print("\n" + ("[PASS] 环境自检通过，可以运行 scripts/predict.py" if ok else "[FAIL] 请先解决上面标 FAIL 的项"))
sys.exit(0 if ok else 1)
