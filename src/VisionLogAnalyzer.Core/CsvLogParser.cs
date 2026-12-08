namespace VisionLogAnalyzer.Core;

/// <summary>
/// 解析视觉检测日志 CSV。第一行是表头（timestamp,station,result,defect），跳过。
/// M1 相比 M0 的升级：字段支持双引号包裹（字段内含逗号时不误拆），
/// 字段不足 3 个的坏行直接跳过，不让一行坏数据拖垮整份报表。
/// </summary>
public sealed class CsvLogParser
{
    public IReadOnlyList<LogRecord> Parse(string text)
    {
        var records = new List<LogRecord>();
        var lines = text.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        foreach (var line in lines.Skip(1)) // 跳过表头
        {
            var fields = SplitFields(line);
            if (fields.Count < 3) continue;
            records.Add(new LogRecord(
                Timestamp: fields[0].Trim(),
                Station: fields[1].Trim(),
                Result: fields[2].Trim(),
                Defect: fields.Count > 3 ? fields[3].Trim() : ""));
        }
        return records;
    }

    /// <summary>按逗号拆字段；双引号包裹的字段内部逗号不拆，引号内的双写引号还原为一个。</summary>
    internal static List<string> SplitFields(string line)
    {
        var fields = new List<string>();
        var current = new System.Text.StringBuilder();
        var inQuotes = false;
        for (var i = 0; i < line.Length; i++)
        {
            var c = line[i];
            if (inQuotes)
            {
                if (c == '"')
                {
                    if (i + 1 < line.Length && line[i + 1] == '"') { current.Append('"'); i++; }
                    else inQuotes = false;
                }
                else current.Append(c);
            }
            else if (c == '"') inQuotes = true;
            else if (c == ',') { fields.Add(current.ToString()); current.Clear(); }
            else current.Append(c);
        }
        fields.Add(current.ToString());
        return fields;
    }
}
