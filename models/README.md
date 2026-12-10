# models 目录说明

`defect-cnn.onnx` 是由 `training/train_export_onnx.py` 真实训练导出的缺陷分类模型（两层卷积小 CNN，输入 1×28×28 灰度，输出 OK/NG 两类 logits）。

训练数据为合成图：OK = 平滑亮斑，NG = 亮斑 + 划痕线或暗点。当前模型在合成测试集上的准确率为 96.7%。它证明的是「训练 → 导出 ONNX → C# 推理 → 批量验证」全流程；真实产线缺陷需用标注图重新训练，模型结构和接口不用改。

批量验证：`GET /api/evaluate/sample?n=100` 用同分布合成标注样本跑验证，返回准确率、NG 检出率、误报率与混淆矩阵；`POST /api/evaluate` 可提交自己的标注样本集。

导出模型的 IR version 已设为 8，兼容 C# 侧 Microsoft.ML.OnnxRuntime 1.22.1；自己导出模型时遇到 “Unsupported model IR version” 就是这个原因。

历史说明：早期版本这里放的是按平均亮度判定的冒烟模型，只验证接口通不通；现已替换为真实训练模型，旧冒烟验证（全 0 → OK、全 255 → NG）不再适用——全白/全黑是训练分布之外的输入，输出仅供参考。
