# VisionLogAnalyzer

**Industrial machine-vision inspection log analyzer (C# / .NET 10).** Reads inspection-log CSV files and reports total count, NG (defect) rate, per-station NG rates, and top defect reasons.

I'm a machine-vision software engineer with 5 years of C#/.NET experience in new-energy battery manufacturing automation (50+ production lines shipped). This is my 0-to-1 engineering practice project: layered architecture (Core / App / Tests), dependency injection, strongly-typed Options binding, and 10 xUnit tests — the parts a team framework usually provides, rebuilt by hand.

**Roadmap:** next step is a Minimal API layer exposing NG Top-10 queries by time range, then an AI inference pipeline (PyTorch training → ONNX export → C# / ONNX Runtime deployment), with LLM-generated log summaries and defect reports.

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

Sample output (10 records): total 10, NG 5, NG rate 50.0%; per-station 60.0% / 50.0% / 33.3%; top defect: scratches (2).

---

工业机器视觉检测日志分析小工具：读取检测日志 CSV，统计总量、NG 率、机台 NG 率与 Top 缺陷原因。

这是我从 0 到 1 练工程化的一次完整实践：过去 5 年 C#/.NET 实战多在团队现有框架上优化修改，这个项目把框架里别人搭好的部分自己搭一遍——分层、依赖注入、配置绑定、单元测试。

## 结构

| 项目 | 职责 |
|---|---|
| `VisionLogAnalyzer.Core` | 纯逻辑：CSV 解析、NG 分析、报表格式化。不读文件、不写控制台，可被单元测试直接覆盖 |
| `VisionLogAnalyzer.App` | 控制台入口，只做组装：读配置、注册 DI、跑报表 |
| `VisionLogAnalyzer.Tests` | xUnit 测试，10 个用例锁住分析逻辑 |

## 运行

需要 .NET 10 SDK：

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

读自己的日志：改 `src/VisionLogAnalyzer.App/appsettings.json` 的 `VisionLog:InputPath`，或传参：

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV 列名：`timestamp,station,result,defect`。解析支持双引号包裹字段（含逗号不误拆），坏行跳过不拖垮整份报表。

样例输出（10 条）：总量 10、NG 5、NG 率 50.0%；极耳飞拍 60.0%、连接片打包机 50.0%、端子3D 33.3%；Top 原因划伤 2 次。

## 练到的工程概念

1. **组合根（Composition Root）**：`Program.cs` 只注册服务，`ReportRunner` 的依赖全部从构造函数进来——依赖可替换、逻辑可测试。
2. **Options 模式**：`appsettings.json` 的 `VisionLog` 节绑定到强类型 `VisionLogOptions`，用 `IOptions<T>` 读取。
3. **可测试的纯逻辑**：`LogAnalyzer.Analyze` 输入记录列表、输出统计结果，无副作用；排序加次级键保证输出稳定、断言不 flaky。

## 下一步

M2 接口化：用 Minimal API 暴露按时间范围查 NG Top10 的接口，Core 层不用改——这正是分层的收益。之后接 AI 推理管线（PyTorch 训练 → ONNX 导出 → C# / ONNX Runtime 部署），并用大模型做日志摘要与缺陷报告生成。

## 说明

学习练手项目，样例数据为构造数据。仓库推送后 GitHub Actions 会自动跑 `dotnet test`。
