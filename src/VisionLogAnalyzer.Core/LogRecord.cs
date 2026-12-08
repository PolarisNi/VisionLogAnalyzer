namespace VisionLogAnalyzer.Core;

/// <summary>一条视觉检测记录。对应日志 CSV 的一行：timestamp,station,result,defect。</summary>
public sealed record LogRecord(string Timestamp, string Station, string Result, string Defect)
{
    public bool IsNg => Result.Equals("NG", StringComparison.OrdinalIgnoreCase);
}

/// <summary>单个机台的统计结果。</summary>
public sealed record StationStats(string Station, int Total, int NgCount)
{
    public double NgRate => Total == 0 ? 0 : (double)NgCount / Total;
}

/// <summary>单个缺陷原因的统计结果。</summary>
public sealed record DefectStats(string Defect, int Count);

/// <summary>一次分析的完整结果：总量、NG 率、按机台排行、Top 缺陷原因。</summary>
public sealed record AnalysisResult(
    int Total,
    int NgCount,
    IReadOnlyList<StationStats> ByStation,
    IReadOnlyList<DefectStats> TopDefects)
{
    public double NgRate => Total == 0 ? 0 : (double)NgCount / Total;
}
