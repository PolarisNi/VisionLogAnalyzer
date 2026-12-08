// 视觉检测日志分析小工具 M1 —— 工程化版
//
// M0 是单个 Program.cs 把读文件、分析、输出全挤在一起；M1 拆成三层：
//   VisionLogAnalyzer.Core  —— 纯逻辑（解析、分析、格式化），可被单元测试直接覆盖
//   VisionLogAnalyzer.App   —— 控制台入口，只做组装：读配置、注册 DI、跑报表
//   VisionLogAnalyzer.Tests —— xUnit 测试，锁住分析逻辑的正确性
//
// 跑法（先装 .NET 10 SDK）：
//   dotnet run --project src/VisionLogAnalyzer.App
//   dotnet test
// 输入路径在 appsettings.json 的 VisionLog:InputPath 里改；
// 也可以直接传参覆盖：dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv

using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using VisionLogAnalyzer.App;
using VisionLogAnalyzer.Core;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.Configure<VisionLogOptions>(
    builder.Configuration.GetSection(VisionLogOptions.SectionName));

builder.Services.AddSingleton<CsvLogParser>();
builder.Services.AddSingleton<LogAnalyzer>();
builder.Services.AddSingleton<ReportFormatter>();
builder.Services.AddSingleton<ReportRunner>();

using var host = builder.Build();
var runner = host.Services.GetRequiredService<ReportRunner>();
return runner.Run(args.FirstOrDefault());
