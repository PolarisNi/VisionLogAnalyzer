# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

**English** | [简体中文](README.zh-CN.md)

**Industrial machine-vision inspection log analyzer (C# / .NET 10)** — console app, HTTP API, and an ONNX inference endpoint, all sharing one tested Core library. Reads inspection-log CSV files and reports total count, NG (defect) rate, per-station NG rates, and top defect reasons, with NG Top-N queries by time range.

I'm a machine-vision software engineer with 5 years of C#/.NET experience in new-energy battery manufacturing automation (50+ production lines shipped). This is my 0-to-1 engineering practice project: layered architecture (Core / App / Api / Tests), dependency injection, strongly-typed Options binding, and 18 xUnit tests — the parts a team framework usually provides, rebuilt by hand.

## Quick start

Console (M1):

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

API (M2):

```bash
MODEL_PATH=$PWD/models/defect-cnn.onnx dotnet run --project src/VisionLogAnalyzer.Api
curl "http://localhost:8080/api/analyze/sample?top=10"
curl "http://localhost:8080/api/analyze/sample?from=2026-10-30%2008:00:03&to=2026-10-30%2008:00:07&top=10"
```

(`MODEL_PATH` points `/api/predict` at a different ONNX model; without it the bundled trained model is used. If no model file is found, the analyze endpoints still work and `/health` reports the model as not loaded.)

Sample output (10 records): total 10, NG 5, NG rate 50.0%; per-station 60.0% / 50.0% / 33.3%; top defect: scratches (2).

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Service and ONNX model status |
| `GET /api/analyze/sample` | Analyze the built-in 10-record sample (smoke test) |
| `POST /api/analyze` | CSV text in the request body → JSON analysis |
| `POST /api/analyze/file` | Multipart CSV upload → JSON analysis |
| `POST /api/predict` | 784 grayscale pixels (28×28) → ONNX OK/NG probabilities |
| `GET /api/evaluate/sample?n=100` | Batch-evaluate the model on synthetic labeled samples: accuracy, NG recall, false-alarm rate, confusion matrix |
| `POST /api/evaluate` | Batch-evaluate on your own labeled sample set (`{samples:[{label,pixels}]}`) |

All analyze endpoints accept `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` for time-range NG Top-N queries. Records whose timestamp cannot be parsed are excluded when a range is given.

Docker:

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

## AI pipeline (train → export → infer)

`training/train_export_onnx.py` trains a small CNN in PyTorch on synthetic 28×28 defect images, exports ONNX (IR pinned to 8 for runtime compatibility), and verifies it with ONNX Runtime. The same file is loaded by the C# `/api/predict` endpoint via ONNX Runtime — training stays in Python, deployment needs no Python. `models/defect-cnn.onnx` is the trained export of that script (96.7% accuracy on the synthetic held-out set; 97.2% on 400 fresh synthetic samples via `/api/evaluate/sample`). Retrain on labeled line data for production use — the endpoint and evaluation logic stay the same.

**Next:** LLM-generated log summaries and defect reports on top of the analysis API.

---

工业机器视觉检测日志分析小工具：读取检测日志 CSV，统计总量、NG 率、机台 NG 率与 Top 缺陷原因，支持按时间范围查 NG Top-N。

这是我从 0 到 1 练工程化的一次完整实践：过去 5 年 C#/.NET 实战多在团队现有框架上优化修改，这个项目把框架里别人搭好的部分自己搭一遍——分层、依赖注入、配置绑定、单元测试。M2 把同一套 Core 逻辑暴露成 HTTP 接口并接上 ONNX 推理，Core 统计逻辑零改动——这正是分层的收益。

## 结构

| 项目 | 职责 |
|---|---|
| `VisionLogAnalyzer.Core` | 纯逻辑：CSV 解析、NG 分析（含时间范围过滤）、报表格式化。不读文件、不写控制台，可被单元测试直接覆盖 |
| `VisionLogAnalyzer.App` | 控制台入口，只做组装：读配置、注册 DI、跑报表 |
| `VisionLogAnalyzer.Api` | Minimal API：分析接口（样例/文本/文件上传、时间范围 Top-N）+ ONNX 推理接口，含演示首页与 Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit 测试，14 个用例锁住分析逻辑（含时间范围过滤） |
| `training/` | PyTorch 训练 → ONNX 导出脚本（合成数据，换真实标注图即可） |
| `models/` | ONNX 冒烟模型（合成数据训练，仅跑通全流程） |

## 运行

需要 .NET 10 SDK：

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet run --project src/VisionLogAnalyzer.Api
dotnet test
```

读自己的日志：改 `src/VisionLogAnalyzer.App/appsettings.json` 的 `VisionLog:InputPath`，或传参：

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV 列名：`timestamp,station,result,defect`。解析支持双引号包裹字段（含逗号不误拆），坏行跳过不拖垮整份报表。

样例输出（10 条）：总量 10、NG 5、NG 率 50.0%；极耳飞拍 60.0%、连接片打包机 50.0%、端子3D 33.3%；Top 原因划伤 2 次。

## 练到的工程概念

1. **组合根（Composition Root）**：`Program.cs` 只注册服务，依赖全部从构造函数进来——依赖可替换、逻辑可测试。
2. **Options 模式**：`appsettings.json` 的 `VisionLog` 节绑定到强类型 `VisionLogOptions`，用 `IOptions<T>` 读取。
3. **可测试的纯逻辑**：`LogAnalyzer.Analyze` 输入记录列表、输出统计结果，无副作用；排序加次级键保证输出稳定、断言不 flaky。
4. **分层的收益**：M2 接口化时 Core 只加了一个时间范围重载，控制台与 API 共用同一套分析逻辑，测试一次锁住两边。
5. **训练与部署解耦**：PyTorch 训练、ONNX 导出、C# 推理，部署侧不依赖 Python；模型加载失败时降级为 503 而不拖垮分析接口。

## 下一步

大模型日志摘要与缺陷报告生成：把分析接口的 JSON 结果喂给 LLM，生成班次级缺陷报告。

## 说明

学习练手项目，样例数据与冒烟模型均为构造/合成数据。仓库推送后 GitHub Actions 会自动构建并跑 `dotnet test`。
