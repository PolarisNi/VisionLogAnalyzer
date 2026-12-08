using System.Globalization;
using System.Text;

namespace VisionLogAnalyzer.Core;

/// <summary>把分析结果格式化为控制台报表。输出格式与 M0 完全一致，方便对照验证。</summary>
public sealed class ReportFormatter
{
    public string Format(AnalysisResult result)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"总量: {result.Total}  NG: {result.NgCount}  NG率: {Rate(result.NgCount, result.Total)}");
        sb.AppendLine("按机台:");
        foreach (var s in result.ByStation)
            sb.AppendLine($"  {s.Station}: {s.Total}件 NG {s.NgCount}件 NG率 {Rate(s.NgCount, s.Total)}");
        sb.AppendLine("Top NG 原因:");
        foreach (var d in result.TopDefects)
            sb.AppendLine($"  {d.Defect}: {d.Count}次");
        return sb.ToString().TrimEnd();
    }

    internal static string Rate(int part, int whole) =>
        whole == 0 ? "0.0%" : $"{((double)part / whole * 100).ToString("F1", CultureInfo.InvariantCulture)}%";
}
