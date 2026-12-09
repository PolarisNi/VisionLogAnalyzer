using VisionLogAnalyzer.Core;
using Xunit;

namespace VisionLogAnalyzer.Tests;

/// <summary>M2 新增：按时间范围过滤后分析（API 层「按时间范围查 NG Top-N」的 Core 支撑）。</summary>
public class LogAnalyzerRangeTests
{
    private static readonly IReadOnlyList<LogRecord> Sample =
    [
        new("2026-10-30 08:00:01", "极耳飞拍", "OK", ""),
        new("2026-10-30 08:00:02", "极耳飞拍", "NG", "划伤"),
        new("2026-10-30 08:00:03", "端子3D", "OK", ""),
        new("2026-10-30 08:00:04", "端子3D", "NG", "尺寸超差"),
        new("2026-10-30 08:00:05", "极耳飞拍", "NG", "划伤"),
        new("2026-10-30 08:00:06", "连接片打包机", "OK", ""),
        new("2026-10-30 08:00:07", "连接片打包机", "NG", "漏检"),
        new("2026-10-30 08:00:08", "极耳飞拍", "OK", ""),
        new("2026-10-30 08:00:09", "端子3D", "OK", ""),
        new("2026-10-30 08:00:10", "极耳飞拍", "NG", "误报"),
    ];

    [Fact]
    public void Analyze_Range_IncludesOnlyRecordsInWindow()
    {
        var result = new LogAnalyzer().Analyze(
            Sample,
            topDefects: 10,
            from: new DateTime(2026, 10, 30, 8, 0, 3),
            to: new DateTime(2026, 10, 30, 8, 0, 7));

        // 窗口内 5 条（03~07 秒）：NG 3 条（尺寸超差、划伤、漏检）
        Assert.Equal(5, result.Total);
        Assert.Equal(3, result.NgCount);
        Assert.Equal(3, result.TopDefects.Count);
    }

    [Fact]
    public void Analyze_Range_OpenEndedFrom()
    {
        var result = new LogAnalyzer().Analyze(
            Sample,
            topDefects: 10,
            from: new DateTime(2026, 10, 30, 8, 0, 8),
            to: null);

        Assert.Equal(3, result.Total);
        Assert.Equal(1, result.NgCount);
        Assert.Equal("误报", result.TopDefects[0].Defect);
    }

    [Fact]
    public void Analyze_Range_UnparseableTimestampExcluded()
    {
        var records = new List<LogRecord>(Sample) { new("not-a-time", "极耳飞拍", "NG", "划伤") };

        var ranged = new LogAnalyzer().Analyze(
            records,
            topDefects: 10,
            from: new DateTime(2026, 10, 30, 8, 0, 0),
            to: new DateTime(2026, 10, 30, 9, 0, 0));

        // 指定范围时坏时间戳不进统计；不指定范围时保持原行为（全量统计）
        Assert.Equal(10, ranged.Total);
        Assert.Equal(11, new LogAnalyzer().Analyze(records).Total);
    }

    [Fact]
    public void Analyze_Range_TopDefectsRespectsLimit()
    {
        var result = new LogAnalyzer().Analyze(
            Sample,
            topDefects: 1,
            from: new DateTime(2026, 10, 30, 8, 0, 0),
            to: new DateTime(2026, 10, 30, 9, 0, 0));

        Assert.Single(result.TopDefects);
        Assert.Equal("划伤", result.TopDefects[0].Defect);
    }
}
