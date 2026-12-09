// VisionLogAnalyzer M2 — Minimal API layer
//
// M1 is a console app: read CSV -> analyze -> print report.
// M2 exposes the same Core logic over HTTP, so it can run in a container
// and be called remotely:
//   GET  /health              service + model status
//   GET  /api/analyze/sample  analyze the built-in sample CSV (deployment smoke test)
//   POST /api/analyze         CSV text in the request body -> JSON analysis
//   POST /api/analyze/file    multipart CSV upload -> JSON analysis
//   POST /api/predict         28x28 grayscale pixels -> ONNX OK/NG inference
//
// All analyze endpoints accept ?from=2026-10-30 08:00:00&to=...&top=10
// to query NG Top-N within a time range (the M1 roadmap item).
//
// Run locally (.NET 10 SDK):
//   dotnet run --project src/VisionLogAnalyzer.Api
//   curl "http://localhost:8080/api/analyze/sample?top=10"
// Model path: MODEL_PATH env var, default ./models/defect-cnn.onnx next to the binary.

using System.Globalization;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using VisionLogAnalyzer.Core;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddSingleton<CsvLogParser>();
builder.Services.AddSingleton<LogAnalyzer>();
builder.Services.AddSingleton<ReportFormatter>();
builder.Services.AddSingleton<DefectModelService>();

// Containers conventionally listen on 8080; PORT overrides it.
var port = Environment.GetEnvironmentVariable("PORT") ?? "8080";
builder.WebHost.UseUrls($"http://0.0.0.0:{port}");

var app = builder.Build();

// Demo home page: open the root URL after deploying, no need to memorize paths.
app.MapGet("/", () => Results.Content("""
    <!doctype html>
    <html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>VisionLogAnalyzer 演示</title>
    <style>body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:720px;margin:40px auto;padding:0 20px;line-height:1.7;color:#1a1a1a}code{background:#f2f2f2;padding:2px 6px;border-radius:4px}a{color:#0b5cad}pre{background:#111;color:#d6ffd6;padding:14px;border-radius:8px;overflow:auto;font-size:13px}button{padding:8px 16px;border:0;border-radius:6px;background:#0b5cad;color:#fff;cursor:pointer}</style></head>
    <body>
    <h1>VisionLogAnalyzer 演示</h1>
    <p>视觉检测日志分析接口（C# / .NET Minimal API）。M1 的分析逻辑接口化后部署在云端，ONNX 模型在服务端推理。</p>
    <h2>一键验证</h2>
    <p><button onclick="run()">跑样例分析</button> <a href="/health">健康检查</a></p>
    <pre id="out">点上面的按钮，或直接访问 /api/analyze/sample</pre>
    <h2>接口</h2>
    <ul>
      <li><code>GET /health</code> 服务与模型状态</li>
      <li><code>GET /api/analyze/sample</code> 内置 10 条样例日志分析（总量 10、NG 5、NG 率 50.0%）</li>
      <li><code>POST /api/analyze</code> 请求体发 CSV 文本（timestamp,station,result,defect）</li>
      <li><code>POST /api/analyze/file</code> 上传 CSV 文件</li>
      <li><code>POST /api/predict</code> 发 784 个灰度像素，返回 OK/NG 概率</li>
      <li>分析接口都支持 <code>?from=2026-10-30 08:00:00&amp;to=2026-10-30 09:00:00&amp;top=10</code> 按时间范围查 NG Top-N</li>
    </ul>
    <script>
    async function run(){const el=document.getElementById('out');el.textContent='请求中…';try{const r=await fetch('/api/analyze/sample');const j=await r.json();el.textContent=j.report||JSON.stringify(j,null,2);}catch(e){el.textContent='请求失败：'+e;}}
    </script>
    </body></html>
    """, "text/html; charset=utf-8"));

app.MapGet("/health", (DefectModelService model) => Results.Ok(new
{
    status = "ok",
    service = "VisionLogAnalyzer.Api",
    modelLoaded = model.IsLoaded,
    modelPath = model.ModelPath,
    modelError = model.LoadError,
}));

app.MapGet("/api/analyze/sample", (HttpRequest request, CsvLogParser parser, LogAnalyzer analyzer, ReportFormatter formatter) =>
{
    var (from, to, top, error) = ParseRange(request);
    if (error is not null) return Results.BadRequest(new { error });

    var result = analyzer.Analyze(parser.Parse(SampleCsv.Text), top, from, to);
    return Results.Ok(new { result, report = formatter.Format(result) });
});

app.MapPost("/api/analyze", async (HttpRequest request, CsvLogParser parser, LogAnalyzer analyzer, ReportFormatter formatter) =>
{
    using var reader = new StreamReader(request.Body);
    var csv = await reader.ReadToEndAsync();
    if (string.IsNullOrWhiteSpace(csv))
        return Results.BadRequest(new { error = "请求体为空：请把 CSV 文本（timestamp,station,result,defect）直接作为请求体发送。" });

    var (from, to, top, error) = ParseRange(request);
    if (error is not null) return Results.BadRequest(new { error });

    var result = analyzer.Analyze(parser.Parse(csv), top, from, to);
    return Results.Ok(new { result, report = formatter.Format(result) });
});

app.MapPost("/api/analyze/file", async (HttpRequest request, IFormFile file, CsvLogParser parser, LogAnalyzer analyzer, ReportFormatter formatter) =>
{
    if (file.Length == 0)
        return Results.BadRequest(new { error = "上传文件为空。" });

    var (from, to, top, error) = ParseRange(request);
    if (error is not null) return Results.BadRequest(new { error });

    using var reader = new StreamReader(file.OpenReadStream());
    var csv = await reader.ReadToEndAsync();
    var result = analyzer.Analyze(parser.Parse(csv), top, from, to);
    return Results.Ok(new { result, report = formatter.Format(result) });
}).DisableAntiforgery();

app.MapPost("/api/predict", (PredictRequest request, DefectModelService model) =>
{
    if (!model.IsLoaded)
        return Results.Json(
            new { error = $"ONNX 模型未加载（路径：{model.ModelPath}）。先跑 training/train_export_onnx.py 导出模型，再把 defect-cnn.onnx 放到该路径或用 MODEL_PATH 环境变量指定。", detail = model.LoadError },
            statusCode: StatusCodes.Status503ServiceUnavailable);

    if (request.Pixels is null || request.Pixels.Length != 28 * 28)
        return Results.BadRequest(new { error = "pixels 必须是长度 784 的数组（28x28 灰度图，按行展开，取值 0-255 或 0-1）。" });

    var prediction = model.Predict(request.Pixels);
    return Results.Ok(prediction);
});

app.Run();

/// <summary>解析 ?from=&amp;to=&amp;top= 查询参数；格式错误时返回可读的报错而不是静默忽略。</summary>
static (DateTime? From, DateTime? To, int Top, string? Error) ParseRange(HttpRequest request)
{
    DateTime? from = null, to = null;

    if (request.Query.TryGetValue("from", out var fromText) && !string.IsNullOrWhiteSpace(fromText))
    {
        if (!DateTime.TryParse(fromText, CultureInfo.InvariantCulture, DateTimeStyles.None, out var f))
            return (null, null, 0, $"from 格式无法解析：{fromText}（示例：2026-10-30 08:00:00）");
        from = f;
    }

    if (request.Query.TryGetValue("to", out var toText) && !string.IsNullOrWhiteSpace(toText))
    {
        if (!DateTime.TryParse(toText, CultureInfo.InvariantCulture, DateTimeStyles.None, out var t))
            return (null, null, 0, $"to 格式无法解析：{toText}（示例：2026-10-30 09:00:00）");
        to = t;
    }

    if (from is not null && to is not null && from > to)
        return (null, null, 0, "from 不能晚于 to。");

    var top = int.TryParse(request.Query["top"], out var parsed) ? parsed : 3;
    return (from, to, top, null);
}

/// <summary>推理请求：28x28 灰度像素，按行展开。</summary>
public sealed record PredictRequest(float[] Pixels);

/// <summary>
/// ONNX 推理服务：训练在 Python（Kaggle/AutoDL）完成，导出 ONNX 后由 C# 加载推理。
/// 这对应学习目标里的“训练→导出→推理”全流程，部署侧不依赖 Python 环境。
/// </summary>
public sealed class DefectModelService : IDisposable
{
    private readonly InferenceSession? _session;
    private readonly string? _inputName;

    public string ModelPath { get; }
    public string? LoadError { get; private set; }
    public bool IsLoaded => _session is not null;

    public DefectModelService(ILogger<DefectModelService> logger)
    {
        ModelPath = Environment.GetEnvironmentVariable("MODEL_PATH")
            ?? Path.Combine(AppContext.BaseDirectory, "models", "defect-cnn.onnx");

        if (!File.Exists(ModelPath))
        {
            LoadError = "模型文件不存在。";
            logger.LogWarning("未找到 ONNX 模型：{ModelPath}。/api/predict 将返回 503，其余接口不受影响。", ModelPath);
            return;
        }

        try
        {
            _session = new InferenceSession(ModelPath);
            _inputName = _session.InputMetadata.Keys.First();
            logger.LogInformation("ONNX 模型已加载：{ModelPath}，输入：{InputName}", ModelPath, _inputName);
        }
        catch (Exception ex)
        {
            // 模型损坏或版本不兼容时不要拖垮整个服务：分析接口继续可用，/health 和 /api/predict 报告具体原因。
            LoadError = ex.Message;
            logger.LogError(ex, "ONNX 模型加载失败：{ModelPath}。常见原因是导出时 IR 版本高于运行时支持上限，训练脚本已把 IR 版本压到 8。", ModelPath);
        }
    }

    public object Predict(float[] pixels)
    {
        // 训练脚本的预处理：像素除以 255 归一化到 0-1。这里兼容 0-255 和 0-1 两种输入。
        var max = pixels.Max();
        var scale = max > 1.5f ? 255f : 1f;
        var normalized = pixels.Select(p => p / scale).ToArray();

        var input = new DenseTensor<float>(normalized, [1, 1, 28, 28]);
        using var results = _session!.Run([NamedOnnxValue.CreateFromTensor(_inputName!, input)]);
        var logits = results.First().AsEnumerable<float>().ToArray();

        // softmax 把 logits 变成概率
        var maxLogit = logits.Max();
        var exps = logits.Select(v => Math.Exp(v - maxLogit)).ToArray();
        var sum = exps.Sum();
        var probs = exps.Select(e => e / sum).ToArray();

        var labelIndex = Array.IndexOf(probs, probs.Max());
        return new
        {
            label = labelIndex == 1 ? "NG" : "OK",
            probabilities = new { ok = probs[0], ng = probs[1] },
            note = "演示模型由合成数据训练，仅用于跑通全流程；真实缺陷模型需用产线标注数据重新训练。",
        };
    }

    public void Dispose() => _session?.Dispose();
}

/// <summary>与 M1 样例一致的 10 条日志，用于部署后快速验证接口。</summary>
public static class SampleCsv
{
    public const string Text = """
        timestamp,station,result,defect
        2026-10-30 08:00:01,极耳飞拍,OK,
        2026-10-30 08:00:02,极耳飞拍,NG,划伤
        2026-10-30 08:00:03,端子3D,OK,
        2026-10-30 08:00:04,端子3D,NG,尺寸超差
        2026-10-30 08:00:05,极耳飞拍,NG,划伤
        2026-10-30 08:00:06,连接片打包机,OK,
        2026-10-30 08:00:07,连接片打包机,NG,漏检
        2026-10-30 08:00:08,极耳飞拍,OK,
        2026-10-30 08:00:09,端子3D,OK,
        2026-10-30 08:00:10,极耳飞拍,NG,误报
        """;
}
