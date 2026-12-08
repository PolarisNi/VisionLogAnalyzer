using VisionLogAnalyzer.Core;
using Xunit;

namespace VisionLogAnalyzer.Tests;

public class LogAnalyzerTests
{
    // 与 M0 样例同一份 10 条数据：总量 10、NG 5、NG率 50%。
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
    public void Analyze_Sample_TotalAndNgRate()
    {
        var result = new LogAnalyzer().Analyze(Sample);
        Assert.Equal(10, result.Total);
        Assert.Equal(5, result.NgCount);
        Assert.Equal(0.5, result.NgRate, precision: 10);
    }

    [Fact]
    public void Analyze_Sample_StationsOrderedByNgRateDesc()
    {
        var result = new LogAnalyzer().Analyze(Sample);
        Assert.Equal(["极耳飞拍", "连接片打包机", "端子3D"], result.ByStation.Select(s => s.Station));
        Assert.Equal(0.6, result.ByStation[0].NgRate, precision: 10);
    }

    [Fact]
    public void Analyze_Sample_TopDefectIsScratch()
    {
        var result = new LogAnalyzer().Analyze(Sample);
        Assert.Equal("划伤", result.TopDefects[0].Defect);
        Assert.Equal(2, result.TopDefects[0].Count);
        Assert.Equal(3, result.TopDefects.Count);
    }

    [Fact]
    public void Analyze_EmptyInput_DoesNotCrash()
    {
        var result = new LogAnalyzer().Analyze([]);
        Assert.Equal(0, result.Total);
        Assert.Equal(0, result.NgRate);
        Assert.Empty(result.ByStation);
        Assert.Empty(result.TopDefects);
    }

    [Fact]
    public void Analyze_AllOk_NgRateZero()
    {
        var result = new LogAnalyzer().Analyze([new("t", "机台A", "OK", "")]);
        Assert.Equal(0, result.NgCount);
        Assert.Empty(result.TopDefects);
    }

    [Fact]
    public void Format_Sample_MatchesM0Output()
    {
        var text = new ReportFormatter().Format(new LogAnalyzer().Analyze(Sample));
        Assert.Contains("总量: 10  NG: 5  NG率: 50.0%", text);
        Assert.Contains("极耳飞拍: 5件 NG 3件 NG率 60.0%", text);
        Assert.Contains("划伤: 2次", text);
    }
}
