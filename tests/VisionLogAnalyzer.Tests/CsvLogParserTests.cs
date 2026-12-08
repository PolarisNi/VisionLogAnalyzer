using VisionLogAnalyzer.Core;
using Xunit;

namespace VisionLogAnalyzer.Tests;

public class CsvLogParserTests
{
    private const string Sample = """
        timestamp,station,result,defect
        2026-10-30 08:00:01,极耳飞拍,OK,
        2026-10-30 08:00:02,极耳飞拍,NG,划伤
        2026-10-30 08:00:03,端子3D,OK,
        """;

    [Fact]
    public void Parse_SkipsHeader_AndReadsAllRows()
    {
        var records = new CsvLogParser().Parse(Sample);
        Assert.Equal(3, records.Count);
        Assert.Equal("极耳飞拍", records[0].Station);
        Assert.False(records[0].IsNg);
        Assert.True(records[1].IsNg);
        Assert.Equal("划伤", records[1].Defect);
    }

    [Fact]
    public void Parse_SkipsMalformedLines()
    {
        var text = "timestamp,station,result,defect\n坏行\n2026-10-30 08:00:01,极耳飞拍,NG,划伤\n";
        var records = new CsvLogParser().Parse(text);
        Assert.Single(records);
    }

    [Fact]
    public void Parse_HandlesQuotedFieldWithComma()
    {
        var text = "timestamp,station,result,defect\n2026-10-30 08:00:01,\"机台,A\",NG,\"划伤,严重\"\n";
        var records = new CsvLogParser().Parse(text);
        Assert.Single(records);
        Assert.Equal("机台,A", records[0].Station);
        Assert.Equal("划伤,严重", records[0].Defect);
    }

    [Fact]
    public void Parse_EmptyText_ReturnsEmpty()
    {
        Assert.Empty(new CsvLogParser().Parse("timestamp,station,result,defect\n"));
    }
}
