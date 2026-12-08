using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using VisionLogAnalyzer.Core;

namespace VisionLogAnalyzer.App;

/// <summary>
/// 报表运行服务：读配置 → 读文件（或样例兜底）→ 解析 → 分析 → 输出。
/// 依赖全部通过构造函数注入，Program.cs 只负责组装——这就是 DI 在这个小项目里的样子。
/// </summary>
public sealed class ReportRunner(
    CsvLogParser parser,
    LogAnalyzer analyzer,
    ReportFormatter formatter,
    IOptions<VisionLogOptions> options,
    ILogger<ReportRunner> logger)
{
    private const string SampleCsv = """
        timestamp,station,result,defect
        2026-10-30 08:00:01,极耳飞拍,OK,
        2026-10-30 08:00:02,极耳飞拍,NG,划伤
        2026-10-30 08:00:03,端子3D,OK,
        2026-10-30 08:00:04,端子3D,NG,尺寸超差
        2026-10-30 08:00:05,极耳飞拍,NG,划伤
        2026-10-30 08:00:06,连接片打包机,OK,
        2026-10-30 08:00:07,连接片打包机,NG,漏检
        2026-10-30 08:00:08,极耳飞拍,OK,
        2026-10-30 08:00:09,端子3D,OK,
        2026-10-30 08:00:10,极耳飞拍,NG,误报
        """;

    public int Run(string? pathOverride)
    {
        var opts = options.Value;
        var text = ReadInput(pathOverride ?? opts.InputPath, opts.UseSampleWhenMissing);
        if (text is null) return 1;

        var records = parser.Parse(text);
        logger.LogInformation("解析完成：共 {Count} 条检测记录", records.Count);

        var result = analyzer.Analyze(records, opts.TopDefects);
        Console.WriteLine(formatter.Format(result));
        return 0;
    }

    private string? ReadInput(string inputPath, bool useSampleWhenMissing)
    {
        var resolved = ResolvePath(inputPath);
        if (resolved is not null)
        {
            logger.LogInformation("读取日志文件：{Path}", resolved);
            return File.ReadAllText(resolved);
        }

        if (useSampleWhenMissing)
        {
            logger.LogWarning("找不到输入文件 {Path}，使用内置样例数据（10 条）", inputPath);
            return SampleCsv;
        }

        logger.LogError("找不到输入文件：{Path}。请检查 appsettings.json 的 VisionLog:InputPath，或把 CSV 路径作为命令行参数传入。", inputPath);
        return null;
    }

    private static string? ResolvePath(string inputPath)
    {
        if (File.Exists(inputPath)) return Path.GetFullPath(inputPath);
        var besideApp = Path.Combine(AppContext.BaseDirectory, inputPath);
        return File.Exists(besideApp) ? besideApp : null;
    }
}
