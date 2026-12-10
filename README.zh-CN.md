# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

[English](README.md) | **简体中文**

**在线演示：** http://43.142.96.215:8080/ （打开即显示模型验证结论，无需安装）

**检测日志进来，NG 率、漏检、误报一次算清，模型好不好当场验证**（C# / .NET 10）。控制台程序与 HTTP 接口共用同一套有测试覆盖的 Core 库：日志分析（含时间范围 NG Top-N）、ONNX 推理、带混淆矩阵的批量模型验证。

我是一名机器视觉软件工程师，有 5 年新能源电池制造自动化领域的 C#/.NET 经验（50+ 条产线落地）。这是我从 0 到 1 练工程化的项目：分层架构（Core / App / Api / Tests）、依赖注入、强类型 Options 绑定、18 个 xUnit 测试。团队框架里别人搭好的部分，在这里自己搭一遍。

## 快速开始

控制台（M1）：

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

接口（M2）：

```bash
dotnet run --project src/VisionLogAnalyzer.Api
curl "http://localhost:8080/api/analyze/sample?top=10"
curl "http://localhost:8080/api/analyze/sample?from=2026-10-30%2008:00:03&to=2026-10-30%2008:00:07&top=10"
```

浏览器打开 http://localhost:8080/ 是演示页。第一屏自动跑批量验证，显示准确率、NG 检出率、误报率、混淆矩阵和判错样本。往下是预置样本图，点任意一张看单张判定，其中包含一张已知漏检的 NG。

（仓库内置的训练模型会在构建时自动拷贝到输出目录并加载，无需设环境变量。`MODEL_PATH` 只在要让 `/api/predict` 指向其他 ONNX 模型时才需要：PowerShell 里 `$env:MODEL_PATH = "路径\model.onnx"`，bash 里 `MODEL_PATH=路径/model.onnx`。若找不到模型文件，分析接口照常工作，`/health` 会报告模型未加载。）

样例输出（10 条）：总量 10、NG 5、NG 率 50.0%；机台 NG 率 60.0% / 50.0% / 33.3%；Top 原因划伤 2 次。

读自己的日志：改 `src/VisionLogAnalyzer.App/appsettings.json` 的 `VisionLog:InputPath`，或传参：

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV 列名：`timestamp,station,result,defect`。解析支持双引号包裹字段（含逗号不误拆），坏行跳过不拖垮整份报表。

## 接口一览

| 接口 | 说明 |
|---|---|
| `GET /health` | 服务与 ONNX 模型状态 |
| `GET /api/analyze/sample` | 分析内置 10 条样例（冒烟测试） |
| `POST /api/analyze` | 请求体传 CSV 文本 → JSON 分析结果 |
| `POST /api/analyze/file` | multipart 上传 CSV 文件 → JSON 分析结果 |
| `POST /api/predict` | 784 个灰度像素（28×28）→ ONNX OK/NG 概率 |
| `GET /api/evaluate/sample?n=100` | 合成标注样本批量验证：准确率、NG 检出率、误报率、混淆矩阵 |
| `POST /api/evaluate` | 提交自有标注样本集批量验证（`{samples:[{label,pixels}]}`） |
| `GET /api/samples/preset` | 演示页预置样本图 8 张（4 OK、3 NG、1 张已知漏检）；任选一张发给 `/api/predict` 看判定 |

所有分析接口都支持 `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` 按时间范围查 NG Top-N。指定范围时，时间戳解析失败的记录会被排除。

Docker：

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

## AI 管线（训练 → 导出 → 推理）

`training/train_export_onnx.py` 用 PyTorch 在合成的 28×28 缺陷图上训练一个小型 CNN，导出 ONNX（IR 压到 8 保证运行时兼容），并用 ONNX Runtime 验证。C# 的 `/api/predict` 接口通过 ONNX Runtime 加载同一个模型文件。训练留在 Python，部署不需要 Python。`models/defect-cnn.onnx` 是该脚本的训练导出（合成留出集准确率 96.7%；经 `/api/evaluate/sample` 在 400 张新合成样本上验证为 97.2%）。上产线前换真实标注数据重训即可，接口与验证逻辑不用改。

**下一步：** 在分析接口之上接大模型，生成日志摘要与缺陷报告。

## 结构

| 项目 | 职责 |
|---|---|
| `VisionLogAnalyzer.Core` | 纯逻辑：CSV 解析、NG 分析（含时间范围过滤）、模型验证指标计算、报表格式化。不读文件、不写控制台，可被单元测试直接覆盖 |
| `VisionLogAnalyzer.App` | 控制台入口，只做组装：读配置、注册 DI、跑报表 |
| `VisionLogAnalyzer.Api` | Minimal API：分析接口（样例/文本/文件上传、时间范围 Top-N）+ ONNX 推理与批量验证接口，含演示首页与 Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit 测试，18 个用例锁住分析逻辑、时间范围过滤与验证指标计算 |
| `training/` | PyTorch 训练 → ONNX 导出脚本（合成数据，换真实标注图即可） |
| `models/` | ONNX 缺陷分类模型（合成数据训练导出，合成测试集准确率 96.7%） |

## 练到的工程概念

1. **组合根（Composition Root）**：`Program.cs` 只注册服务，依赖全部从构造函数进来，依赖可替换、逻辑可测试。
2. **Options 模式**：`appsettings.json` 的 `VisionLog` 节绑定到强类型 `VisionLogOptions`，用 `IOptions<T>` 读取。
3. **可测试的纯逻辑**：`LogAnalyzer.Analyze` 输入记录列表、输出统计结果，无副作用；排序加次级键保证输出稳定、断言不 flaky。
4. **分层的收益**：M2 接口化时 Core 只加了一个时间范围重载，控制台与 API 共用同一套分析逻辑，测试一次锁住两边。
5. **训练与部署解耦**：PyTorch 训练、ONNX 导出、C# 推理，部署侧不依赖 Python；模型加载失败时降级为 503 而不拖垮分析接口。

## 说明

学习练手项目。样例数据与训练数据均为构造/合成数据；模型在这些合成图上训练，可通过 `/api/evaluate` 批量验证。仓库推送后 GitHub Actions 会自动构建并跑 `dotnet test`。

## 许可证

[MIT](LICENSE)
