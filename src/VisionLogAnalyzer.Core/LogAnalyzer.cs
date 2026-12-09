namespace VisionLogAnalyzer.Core;

/// <summary>
/// 纯分析逻辑：输入记录列表，输出统计结果。不读文件、不写控制台，
/// 所以能被单元测试直接覆盖——这是 M1 把逻辑从 Program.cs 拆出来的核心原因。
/// </summary>
public sealed class LogAnalyzer
{
    /// <summary>
    /// 按时间范围分析：只统计 timestamp 落在 [from, to] 内的记录（任一端为 null 表示不限）。
    /// 时间戳无法解析的记录在指定范围时会被排除——宁可少算，不可错算。
    /// M2 的 API 层用这个重载实现「按时间范围查 NG Top-N」，Core 的统计逻辑本身不改。
    /// </summary>
    public AnalysisResult Analyze(
        IReadOnlyList<LogRecord> records,
        int topDefects,
        DateTime? from,
        DateTime? to)
    {
        if (from is null && to is null)
            return Analyze(records, topDefects);

        var filtered = records
            .Where(r => DateTime.TryParse(
                r.Timestamp,
                System.Globalization.CultureInfo.InvariantCulture,
                System.Globalization.DateTimeStyles.None,
                out var ts)
                && (from is null || ts >= from.Value)
                && (to is null || ts <= to.Value))
            .ToList();

        return Analyze(filtered, topDefects);
    }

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
