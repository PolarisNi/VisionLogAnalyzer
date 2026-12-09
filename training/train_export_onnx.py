#!/usr/bin/env python3
"""
训练 -> 导出 -> 推理 全流程演示脚本（合成视觉缺陷数据）。

目的不是刷精度，而是把你学习目标里的闭环跑通：
  Python/PyTorch 训练一个小 CNN（OK/NG 二分类）
  -> 导出 ONNX
  -> 用 ONNX Runtime 验证推理
  -> 同一个 ONNX 文件交给 C# 的 /api/predict 接口加载

数据是合成的 28x28 灰度图：
  OK：平滑的亮斑（模拟正常成像）
  NG：亮斑 + 划痕线 / 暗点（模拟划伤、脏污类缺陷）
真实项目里把 generate_dataset 换成产线标注图即可，模型和导出流程不用改。

跑法：
  pip install -r requirements.txt
  python train_export_onnx.py                 # 完整训练+导出+验证
  python train_export_onnx.py --dry-run       # 只生成数据看统计（不需要 torch）
  python train_export_onnx.py --epochs 5      # 快速版
在 Kaggle / Colab / AutoDL 上直接跑这个文件即可，有 GPU 自动用 GPU。
"""

import argparse
import json
import os
import sys

import numpy as np

IMG = 28
SEED = 42


def generate_dataset(n_per_class: int = 2000, seed: int = SEED):
    """生成合成数据。只依赖 numpy，所以 --dry-run 在任何环境都能跑。"""
    rng = np.random.default_rng(seed)
    images, labels = [], []

    yy, xx = np.mgrid[0:IMG, 0:IMG]

    def base_blob():
        cx, cy = rng.uniform(10, 18, size=2)
        sigma = rng.uniform(3.5, 6.0)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        noise = rng.normal(0, 0.03, size=(IMG, IMG))
        return np.clip(blob + noise, 0, 1)

    for _ in range(n_per_class):  # OK
        images.append(base_blob())
        labels.append(0)

    for _ in range(n_per_class):  # NG：划痕或暗点
        img = base_blob()
        if rng.random() < 0.5:  # 划痕：一条暗线
            y0 = rng.integers(4, IMG - 4)
            slope = rng.uniform(-0.4, 0.4)
            for x in range(IMG):
                y = int(y0 + slope * (x - IMG // 2))
                if 0 <= y < IMG:
                    img[y, x] = max(0.0, img[y, x] - rng.uniform(0.5, 0.9))
        else:  # 暗点：一块暗斑
            cx, cy = rng.uniform(6, 22, size=2)
            r = rng.uniform(1.5, 3.0)
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            img[mask] = np.clip(img[mask] - rng.uniform(0.4, 0.8), 0, 1)
        images.append(np.clip(img, 0, 1))
        labels.append(1)

    x = np.stack(images).astype(np.float32)[:, None, :, :]  # NCHW
    y = np.array(labels, dtype=np.int64)
    idx = rng.permutation(len(y))
    return x[idx], y[idx]


def main():
    parser = argparse.ArgumentParser(description="训练缺陷分类小 CNN 并导出 ONNX")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--n-per-class", type=int, default=2000)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models", "defect-cnn.onnx"))
    parser.add_argument("--dry-run", action="store_true", help="只生成数据并打印统计，不训练")
    args = parser.parse_args()

    x, y = generate_dataset(args.n_per_class)
    print(f"数据集：{x.shape[0]} 张，OK={(y == 0).sum()}，NG={(y == 1).sum()}，像素范围 {x.min():.2f}-{x.max():.2f}")
    if args.dry_run:
        print("dry-run 完成：数据生成正常。去掉 --dry-run 即可训练（需要 torch）。")
        return

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"训练设备：{device}" + (f"（{torch.cuda.get_device_name(0)}）" if device == "cuda" else ""))

    split = int(len(y) * 0.85)
    train_ds = TensorDataset(torch.from_numpy(x[:split]), torch.from_numpy(y[:split]))
    test_ds = TensorDataset(torch.from_numpy(x[split:]), torch.from_numpy(y[split:]))
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=256)

    class DefectCnn(nn.Module):
        """小 CNN：两层卷积 + 全连接。输入 1x28x28，输出 2 类 logits（OK, NG）。"""

        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28->14
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14->7
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    model = DefectCnn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        print(f"epoch {epoch}/{args.epochs}  loss={total_loss / len(train_ds):.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in test_dl:
            pred = model(xb.to(device)).argmax(dim=1).cpu()
            correct += (pred == yb).sum().item()
    acc = correct / len(test_ds)
    print(f"测试集准确率：{acc:.3f}（合成数据，真实产线数据需重新训练评估）")

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dummy = torch.zeros(1, 1, IMG, IMG, device=device)
    torch.onnx.export(
        model, dummy, out_path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    # 兼容性处理：新版 torch/onnx 导出的 IR 版本可能高于 C# 侧 Microsoft.ML.OnnxRuntime 的支持上限，
    # 加载时会报 "Unsupported model IR version"。把 IR 版本压到 8，opset 17 的算子不受影响。
    import onnx

    exported = onnx.load(out_path)
    exported.ir_version = 8
    onnx.save(exported, out_path)
    print(f"ONNX 已导出：{out_path}（IR version 已设为 8，兼容 C# ONNX Runtime）")

    meta = {"labels": ["OK", "NG"], "input_shape": [1, 1, IMG, IMG], "normalize": "pixels/255", "test_accuracy": round(acc, 4)}
    with open(os.path.join(os.path.dirname(out_path), "labels.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 用 ONNX Runtime 独立验证一遍，确认导出的模型能被 C# 侧同样的运行时加载
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        sample = x[:8]
        logits = session.run(None, {"input": sample})[0]
        pred = logits.argmax(axis=1)
        print(f"ONNX Runtime 验证：前 8 张预测 {pred.tolist()}，真实 {y[:8].tolist()}")
    except ImportError:
        print("未安装 onnxruntime，跳过验证（pip install onnxruntime 后可复验）。")

    print("下一步：把 defect-cnn.onnx 放到 API 的 models/ 目录，启动 API 后调用 POST /api/predict。")


if __name__ == "__main__":
    sys.exit(main())
