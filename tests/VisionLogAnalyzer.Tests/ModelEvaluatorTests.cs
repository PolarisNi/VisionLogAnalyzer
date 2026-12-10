using VisionLogAnalyzer.Core;
using Xunit;

namespace VisionLogAnalyzer.Tests;

public sealed class ModelEvaluatorTests
{
    [Fact]
    public void Evaluate_CountsConfusionMatrix()
    {
        var samples = new[]
        {
            new LabeledPrediction("NG", "NG"), // 检出
            new LabeledPrediction("NG", "NG"),
            new LabeledPrediction("NG", "OK"), // 漏检
            new LabeledPrediction("OK", "NG"), // 误报
            new LabeledPrediction("OK", "OK"),
            new LabeledPrediction("OK", "OK"),
        };

        var r = ModelEvaluator.Evaluate(samples);

        Assert.Equal(6, r.Total);
        Assert.Equal(4, r.Correct);
        Assert.Equal(2, r.TrueNg);
        Assert.Equal(1, r.MissedNg);
        Assert.Equal(1, r.FalseAlarm);
        Assert.Equal(2, r.TrueOk);
        Assert.Equal(4.0 / 6, r.Accuracy, precision: 10);
        Assert.Equal(2.0 / 3, r.NgRecall, precision: 10);
        Assert.Equal(1.0 / 3, r.FalseAlarmRate, precision: 10);
        Assert.Equal(2.0 / 3, r.NgPrecision, precision: 10);
    }

    [Fact]
    public void Evaluate_PerfectPredictions_GivesFullScores()
    {
        var samples = new[]
        {
            new LabeledPrediction("NG", "NG"),
            new LabeledPrediction("OK", "OK"),
        };

        var r = ModelEvaluator.Evaluate(samples);

        Assert.Equal(1.0, r.Accuracy);
        Assert.Equal(1.0, r.NgRecall);
        Assert.Equal(0.0, r.FalseAlarmRate);
    }

    [Fact]
    public void Evaluate_Empty_ReturnsZerosInsteadOfDividingByZero()
    {
        var r = ModelEvaluator.Evaluate([]);

        Assert.Equal(0, r.Total);
        Assert.Equal(0.0, r.Accuracy);
        Assert.Equal(0.0, r.NgRecall);
        Assert.Equal(0.0, r.FalseAlarmRate);
        Assert.Equal(0.0, r.NgPrecision);
    }

    [Fact]
    public void Evaluate_LabelCaseInsensitive()
    {
        var r = ModelEvaluator.Evaluate([new LabeledPrediction("ng", "Ng")]);

        Assert.Equal(1, r.TrueNg);
        Assert.Equal(1.0, r.Accuracy);
    }
}
