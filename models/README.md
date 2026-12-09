# models 目录说明

`defect-cnn.onnx` 现在放的是一个**冒烟测试模型**（按平均亮度阈值输出 OK/NG），用途只有一个：部署后立刻验证 C# 的 ONNX 加载和 `/api/predict` 接口通不通，不需要先等训练。

它不是训练出来的缺陷模型，不要用它评估任何真实图片。

跑完 `training/train_export_onnx.py` 后，用训练导出的 `defect-cnn.onnx` 覆盖这个文件（同名），重新部署即可，接口不用改。训练脚本已把导出模型的 IR version 设为 8，兼容 C# 侧 Microsoft.ML.OnnxRuntime 1.22.1；如果你自己导出模型时遇到 “Unsupported model IR version”，就是这个原因。

冒烟验证：全 0 像素 -> OK（概率 0.982），全 255 像素 -> NG（概率 0.982）。
