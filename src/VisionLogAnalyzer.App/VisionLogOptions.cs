namespace VisionLogAnalyzer.App;

/// <summary>对应 appsettings.json 里 "VisionLog" 节的配置。</summary>
public sealed class VisionLogOptions
{
    public const string SectionName = "VisionLog";

    /// <summary>输入 CSV 路径。相对路径时先按当前目录找，再按程序所在目录找。</summary>
    public string InputPath { get; set; } = "vision-log-sample.csv";

    /// <summary>报表里展示的 Top 缺陷原因个数。</summary>
    public int TopDefects { get; set; } = 3;

    /// <summary>找不到输入文件时，是否用内置的 10 条样例数据兜底（方便第一次跑通）。</summary>
    public bool UseSampleWhenMissing { get; set; } = true;
}
