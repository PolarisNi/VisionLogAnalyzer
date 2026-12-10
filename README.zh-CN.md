# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

[English](README.md) | **简体中文**

**在线演示：** http://43.142.96.215:8080/ （打开即显示模型验证结论，无需安装）

**检测日志进来，NG 率、漏检、误报一次算清，模型好不好当场验证**（C# / .NET 10）。

我是一名机器视觉软件工程师，有 5 年新能源电池制造自动化领域的 C#/.NET 经验（50+ 条产线落地）。这是我从 0 到 1 练工程化的项目：分层架构（Core / App / Api / Tests）、依赖注入、强类型 Options 绑定、18 个 xUnit 测试。团队框架里别人搭好的部分，在这里自己搭一遍。

## 功能

- **日志分析**：读取检测日志 CSV，统计总量、NG（缺陷）率、机台 NG 率与 Top 缺陷原因
- **时间范围查询**：按时间窗查 NG Top-N（接口参数 `?from=...&to=...&top=...`）
- **ONNX 推理**：对 28×28 灰度图做 OK/NG 分类（ONNX Runtime）
- **批量模型验证**：对标注样本集算准确率、NG 检出率、误报率、混淆矩阵，并列出前 8 个判错样本（带像素）
- **演示页**：接口根路径的页面第一屏自动跑验证结论，往下可点预置样本看单张判定（含一张已知漏检的 NG）

## 快速开始

需要 .NET 10 SDK。

控制台：

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

接口：

```bash
dotnet run --project src/VisionLogAnalyzer.Api
curl "http://localhost:8080/api/analyze/sample?top=10"
curl "http://localhost:8080/api/analyze/sample?from=2026-10-30%2008:00:03&to=2026-10-30%2008:00:07&top=10"
```

浏览器打开 http://localhost:8080/ 是演示页。

Docker：

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

样例输出（内置 10 条）：总量 10、NG 5、NG 率 50.0%；机台 NG 率 60.0% / 50.0% / 33.3%；Top 原因划伤 2 次。

仓库内置的训练模型会在构建时自动拷贝到输出目录并加载。`MODEL_PATH` 只在要让推理类接口指向其他 ONNX 模型时才需要（PowerShell：先 `$env:MODEL_PATH = "路径\model.onnx"` 再运行；bash：`MODEL_PATH=路径/model.onnx dotnet run --project src/VisionLogAnalyzer.Api`）。若找不到模型文件，分析接口照常工作，predict/evaluate/preset 返回 503，`/health` 会报告模型未加载。

## 接口一览

| 接口 | 说明 |
|---|---|
| `GET /` | 演示页（先跑验证结论，再点预置样本） |
| `GET /health` | 服务与 ONNX 模型状态 |
| `GET /api/analyze/sample` | 分析内置 10 条样例 |
| `POST /api/analyze` | 请求体传 CSV 文本 → JSON 分析结果 |
| `POST /api/analyze/file` | multipart 上传 CSV 文件 → JSON 分析结果 |
| `POST /api/predict` | 784 个灰度像素（28×28，0–255 或 0–1）→ ONNX OK/NG 概率 |
| `GET /api/evaluate/sample?n=200` | 合成标注样本批量验证（n 为每类张数，200 即共 400 张） |
| `POST /api/evaluate` | 提交自有标注样本集批量验证（`{samples:[{label,pixels}]}`） |
| `GET /api/samples/preset` | 演示页预置样本图（内置模型下 8 张：4 OK、3 NG、1 张请求时现找的漏检 NG） |

所有分析接口都支持 `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` 按时间范围查 NG Top-N。指定范围时，时间戳解析失败的记录会被排除。`from`/`to` 格式错误或 `from` 晚于 `to` 时返回 400。

## 用自己的数据

**日志：** 改 `src/VisionLogAnalyzer.App/appsettings.json` 的 `VisionLog:InputPath`，或传参：

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV 列名：`timestamp,station,result,defect`。解析支持双引号包裹字段（含逗号不误拆），坏行跳过不拖垮整份报表。

**模型验证：** 把图片按 OK/NG 标注，转成 28×28 灰度像素数组后提交到 `/api/evaluate`，返回准确率、NG 检出率、误报率、混淆矩阵和前 8 个判错样本（带像素），能直接看到漏检的是哪几张（单次最多 2000 条；每条需 label 为 OK/NG、pixels 为 784 个）。

## AI 管线（训练 → 导出 → 推理）

`training/train_export_onnx.py` 用 PyTorch 在合成的 28×28 缺陷图上训练一个小型 CNN（亮斑 = OK；亮斑 + 暗划痕/暗点 = NG），导出 ONNX（IR 压到 8 保证运行时兼容），装有 onnxruntime 时再用 ONNX Runtime 验证一遍。C# 的 `/api/predict` 接口通过 ONNX Runtime 加载同一个模型文件。训练留在 Python，部署不需要 Python。

`models/defect-cnn.onnx` 是该脚本的训练导出。合成数据上的实测结果：留出集准确率 96.7%；经 `/api/evaluate/sample` 在 400 张新样本上验证，准确率 97.2%、NG 检出率 94.5%、误报率 0%（200 张 NG 漏检 11 张）。上产线前换真实标注数据重训即可，接口与验证逻辑不用改。

## 项目结构

| 项目 | 职责 |
|---|---|
| `VisionLogAnalyzer.Core` | 纯逻辑：CSV 解析、NG 分析（含时间范围过滤）、模型验证指标计算、报表格式化。不读文件、不写控制台 |
| `VisionLogAnalyzer.App` | 控制台入口，只做组装：读配置、注册 DI、跑报表 |
| `VisionLogAnalyzer.Api` | Minimal API：分析接口、ONNX 推理、批量验证、演示页、Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit 测试，18 个用例覆盖 CSV 解析、分析逻辑、时间范围过滤与验证指标 |
| `training/` | PyTorch 训练 → ONNX 导出脚本 |
| `models/` | ONNX 缺陷分类模型 |

## 练到的工程概念

1. **组合根（Composition Root）**：控制台的 `Program.cs` 只注册服务并启动 `ReportRunner`；依赖经构造函数注入（接口处理函数以参数注入），Core 逻辑可在测试里直接构造。
2. **Options 模式**（控制台侧）：`appsettings.json` 的 `VisionLog` 节绑定到强类型 `VisionLogOptions`，用 `IOptions<T>` 读取。
3. **可测试的纯逻辑**：`LogAnalyzer.Analyze` 输入记录列表、输出统计结果，无副作用；排序加次级键保证输出稳定、断言不 flaky。
4. **分层的收益**：接口化时 Core 只加了一个时间范围重载，控制台与 API 共用 Core 里同一套分析逻辑，由 Core 测试覆盖；验证指标也是同样方式落进 Core、挂在两个接口后面。
5. **训练与部署解耦**：PyTorch 训练、ONNX 导出、C# 推理，部署侧不依赖 Python；模型加载失败时推理接口降级为 503，不拖垮分析接口。

## 如实说明

学习练手项目。样例日志与训练图片都是合成数据，模型在这些图上训练，上面的数字只代表合成数据，不代表产线效果。本工具分析的是视觉系统已经判完的日志，自身不做产品图像检测（28×28 分类器是演示用途）。仓库推送后 GitHub Actions 会自动构建并跑 `dotnet test`。

## 许可证

[MIT](LICENSE)
