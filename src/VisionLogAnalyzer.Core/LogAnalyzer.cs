namespace VisionLogAnalyzer.Core;

/// <summary>
/// 纯分析逻辑：输入记录列表，输出统计结果。不读文件、不写控制台，
/// 所以能被单元测试直接覆盖——这是 M1 把逻辑从 Program.cs 拆出来的核心原因。
/// </summary>
public sealed class LogAnalyzer
{
    public AnalysisResult Analyze(IReadOnlyList<LogRecord> records, int topDefects = 3)
    {
        var ngRecords = records.Where(r => r.IsNg).ToList();

        // 按机台：NG 率从高到低；同率时按机台名排序，保证输出稳定、可测。
        var byStation = records
            .GroupBy(r => r.Station)
            .Select(g => new StationStats(g.Key, g.Count(), g.Count(r => r.IsNg)))
            .OrderByDescending(s => s.NgRate)
            .ThenBy(s => s.Station, StringComparer.Ordinal)
            .ToList();

        // Top NG 原因：次数从多到少；同次数时按原因名排序。
        var top = ngRecords
            .Where(r => r.Defect.Length > 0)
            .GroupBy(r => r.Defect)
            .Select(g => new DefectStats(g.Key, g.Count()))
            .OrderByDescending(d => d.Count)
            .ThenBy(d => d.Defect, StringComparer.Ordinal)
            .Take(Math.Max(0, topDefects))
            .ToList();

        return new AnalysisResult(records.Count, ngRecords.Count, byStation, top);
    }
}
