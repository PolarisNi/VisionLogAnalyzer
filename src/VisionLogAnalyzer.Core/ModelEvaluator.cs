namespace VisionLogAnalyzer.Core;

/// <summary>一条带标注的验证样本：真实标签 + 模型预测标签。</summary>
public sealed record LabeledPrediction(string Actual, string Predicted);

/// <summary>
/// 批量验证结果。以 NG 为正类：
/// 漏检 = 真 NG 被判 OK（缺陷流出，最危险）；误报 = 真 OK 被判 NG（好品被拦，浪费产能）。
/// </summary>
public sealed record EvaluationResult(
    int Total,
    int Correct,
    int TrueNg,
    int MissedNg,
    int FalseAlarm,
    int TrueOk)
{
    public double Accuracy => Total == 0 ? 0 : (double)Correct / Total;

    /// <summary>NG 检出率：真 NG 里被判出来的比例。1 - 漏检率。</summary>
    public double NgRecall => TrueNg + MissedNg == 0 ? 0 : (double)TrueNg / (TrueNg + MissedNg);

    /// <summary>误报率：真 OK 里被误判 NG 的比例。</summary>
    public double FalseAlarmRate => FalseAlarm + TrueOk == 0 ? 0 : (double)FalseAlarm / (FalseAlarm + TrueOk);

    /// <summary>NG 精确率：判 NG 的里面真 NG 的比例。</summary>
    public double NgPrecision => TrueNg + FalseAlarm == 0 ? 0 : (double)TrueNg / (TrueNg + FalseAlarm);
}

/// <summary>
/// 纯统计逻辑：把一批 (真实标签, 预测标签) 汇总成准确率与混淆矩阵。
/// 不依赖模型与 IO，所以能被单元测试直接覆盖——和 LogAnalyzer 同样的分层理由。
/// </summary>
public static class ModelEvaluator
{
    public static EvaluationResult Evaluate(IReadOnlyList<LabeledPrediction> samples)
    {
        int trueNg = 0, missedNg = 0, falseAlarm = 0, trueOk = 0;

        foreach (var s in samples)
        {
            bool actualNg = IsNg(s.Actual);
            bool predictedNg = IsNg(s.Predicted);

            if (actualNg && predictedNg) trueNg++;
            else if (actualNg) missedNg++;
            else if (predictedNg) falseAlarm++;
            else trueOk++;
        }

        return new EvaluationResult(samples.Count, trueNg + trueOk, trueNg, missedNg, falseAlarm, trueOk);
    }

    private static bool IsNg(string label) =>
        label.Equals("NG", StringComparison.OrdinalIgnoreCase);
}
