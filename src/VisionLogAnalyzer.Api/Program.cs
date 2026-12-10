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
<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VisionLogAnalyzer</title></head><body style="margin:0;background:#F4F6F9">
<div class="vla">
<style>
.vla{font-family:"Segoe UI","Microsoft YaHei",sans-serif;color:#16202E;background:#F4F6F9;padding:0 0 28px;border-radius:10px;overflow:hidden}
.vla *{box-sizing:border-box}
.vla header{background:#16202E;color:#fff;padding:18px 22px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.vla header h1{font-size:19px;margin:0;font-weight:650}
.vla .lang button{background:transparent;border:1px solid #4A5A6E;color:#C9D4E2;padding:4px 10px;border-radius:6px;cursor:pointer;font-size:12px}
.vla .lang button.on{background:#2563EB;border-color:#2563EB;color:#fff}
.vla section{background:#fff;border:1px solid #DFE5EC;border-radius:10px;margin:14px 14px 0;padding:16px 18px}
.vla h2{font-size:14px;margin:0 0 12px;font-weight:650}
.vla .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
.vla .kpi{background:#F8FAFC;border:1px solid #E4EAF1;border-radius:8px;padding:10px 12px}
.vla .kpi b{font-size:24px;display:block;line-height:1.15}
.vla .kpi span{font-size:12px;color:#5B6B7D}
.vla .kpi .sub{font-size:11px;color:#8A99AB}
.vla .cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px}
@media(max-width:640px){.vla .cols{grid-template-columns:1fr}}
.vla table.mx{border-collapse:collapse;width:100%;font-size:13px}
.vla table.mx th,.vla table.mx td{border:1px solid #E4EAF1;padding:7px 9px;text-align:center}
.vla table.mx th{background:#F8FAFC;color:#42536A;font-weight:600}
.vla td.hit{background:#E8F7EE;font-weight:650}
.vla td.miss{background:#FDECEC;font-weight:650}
.vla .errs{display:flex;flex-wrap:wrap;gap:10px}
.vla .err{text-align:center}
.vla .err canvas{width:72px;height:72px;image-rendering:pixelated;border:1px solid #E4EAF1;border-radius:6px;background:#000}
.vla .err div{font-size:11px;color:#5B6B7D;margin-top:3px}
.vla .row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.vla button.act{background:#2563EB;color:#fff;border:none;padding:7px 14px;border-radius:7px;cursor:pointer;font-size:13px}
.vla button.act:disabled{background:#9DB8E8}
.vla input[type=number],.vla input[type=text]{padding:6px 8px;border:1px solid #CBD5E1;border-radius:6px;font-size:13px;color:#16202E;background:#fff}
.vla label{font-size:12px;color:#42536A}
.vla .samples{display:flex;flex-wrap:wrap;gap:10px}
.vla .samp{cursor:pointer;text-align:center;padding:6px;border:2px solid #E4EAF1;border-radius:8px;background:#fff}
.vla .samp:hover{border-color:#2563EB}
.vla .samp.sel{border-color:#2563EB;background:#EFF4FE}
.vla .samp canvas{width:56px;height:56px;image-rendering:pixelated;border-radius:4px;background:#000;display:block}
.vla .samp div{font-size:11px;margin-top:4px;color:#42536A}
.vla .verdict{margin-top:12px;font-size:14px}
.vla .badge{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:650}
.vla .b-ok{background:#E8F7EE;color:#157347}
.vla .b-ng{background:#FDECEC;color:#B42318}
.vla .b-miss{background:#FFF4E0;color:#9A6700}
.vla .bars{margin-top:14px;display:grid;gap:6px}
.vla .bar{display:grid;grid-template-columns:110px 1fr 52px;gap:8px;align-items:center;font-size:12px}
.vla .track{background:#EEF2F7;border-radius:5px;height:14px;overflow:hidden}
.vla .fill{height:100%;background:#2563EB}
.vla .fill.ng{background:#D92D20}
.vla table.api{border-collapse:collapse;width:100%;font-size:12px}
.vla table.api td{border-top:1px solid #E4EAF1;padding:6px 8px;vertical-align:top}
.vla code{font-family:Consolas,monospace;font-size:12px}
.vla .muted{color:#5B6B7D;font-size:12px}
.vla .err-text{color:#B42318;font-size:13px}
</style>
<header>
  <h1>VisionLogAnalyzer</h1>
  <div class="lang"><button id="zhBtn" class="on">中文</button> <button id="enBtn">EN</button></div>
</header>

<section>
  <h2 data-i="evalTitle">批量验证</h2>
  <div class="kpis">
    <div class="kpi"><b id="kAcc">…</b><span data-i="acc">准确率</span><div class="sub" id="kAccSub"></div></div>
    <div class="kpi"><b id="kRec">…</b><span data-i="rec">NG 检出率</span><div class="sub" id="kRecSub"></div></div>
    <div class="kpi"><b id="kFar">…</b><span data-i="far">误报率</span><div class="sub" id="kFarSub"></div></div>
    <div class="kpi"><b id="kMiss">…</b><span data-i="miss">漏检</span><div class="sub" id="kMissSub"></div></div>
  </div>
  <div class="cols">
    <div>
      <table class="mx">
        <tr><th></th><th data-i="predNg">判 NG</th><th data-i="predOk">判 OK</th></tr>
        <tr><th data-i="actNg">实际 NG</th><td class="hit" id="mTp">–</td><td class="miss" id="mFn">–</td></tr>
        <tr><th data-i="actOk">实际 OK</th><td class="miss" id="mFp">–</td><td class="hit" id="mTn">–</td></tr>
      </table>
      <div class="row" style="margin-top:12px">
        <label><span data-i="perClass">每类样本数</span> <input type="number" id="nInput" value="200" min="5" max="500" style="width:72px"></label>
        <button class="act" id="runEval" data-i="rerun">重新验证</button>
      </div>
      <div class="err-text" id="evalErr"></div>
    </div>
    <div>
      <div class="muted" data-i="errSamples" style="margin-bottom:8px">判错样本</div>
      <div class="errs" id="errs"></div>
    </div>
  </div>
</section>

<section>
  <h2 data-i="pickTitle">点一张样本图，看判定</h2>
  <div class="samples" id="samples"></div>
  <div class="verdict" id="verdict"></div>
</section>

<section>
  <h2 data-i="logTitle">日志分析</h2>
  <div class="row">
    <button class="act" id="runSample" data-i="sampleBtn">分析样例</button>
    <label><span data-i="from">从</span> <input type="text" id="fromT" value="2026-10-30 08:00:03" style="width:150px"></label>
    <label><span data-i="to">到</span> <input type="text" id="toT" value="2026-10-30 08:00:07" style="width:150px"></label>
    <label>Top <input type="number" id="topN" value="10" min="1" max="50" style="width:60px"></label>
    <button class="act" id="runRange" data-i="rangeBtn">按时间范围分析</button>
  </div>
  <div class="row" style="margin-top:10px">
    <input type="file" id="csvFile" accept=".csv">
    <button class="act" id="runFile" data-i="fileBtn">上传 CSV 分析</button>
  </div>
  <div id="logOut"></div>
</section>

<section>
  <h2>API</h2>
  <table class="api">
    <tr><td><code>GET /health</code></td><td data-i="a1">服务与模型状态</td></tr>
    <tr><td><code>GET /api/evaluate/sample?n=200</code></td><td data-i="a2">合成标注样本批量验证</td></tr>
    <tr><td><code>POST /api/evaluate</code></td><td data-i="a3">自有标注样本批量验证</td></tr>
    <tr><td><code>GET /api/samples/preset</code></td><td data-i="a4">预置样本图（含一张已知漏检）</td></tr>
    <tr><td><code>POST /api/predict</code></td><td data-i="a5">784 个像素 → OK/NG 概率</td></tr>
    <tr><td><code>GET /api/analyze/sample</code></td><td data-i="a6">分析内置样例</td></tr>
    <tr><td><code>POST /api/analyze/file</code></td><td data-i="a7">上传 CSV 分析</td></tr>
  </table>
</section>
</div>
<script>
(function(){
var I={
 zh:{evalTitle:"批量验证",acc:"准确率",rec:"NG 检出率",far:"误报率",miss:"漏检",predNg:"判 NG",predOk:"判 OK",actNg:"实际 NG",actOk:"实际 OK",perClass:"每类样本数",rerun:"重新验证",errSamples:"判错样本",pickTitle:"点一张样本图，看判定",logTitle:"日志分析",sampleBtn:"分析样例",from:"从",to:"到",rangeBtn:"按时间范围分析",fileBtn:"上传 CSV 分析",a1:"服务与模型状态",a2:"合成标注样本批量验证",a3:"自有标注样本批量验证",a4:"预置样本图（含一张已知漏检）",a5:"784 个像素 → OK/NG 概率",a6:"分析内置样例",a7:"上传 CSV 分析",correct:"判对",ofTotal:"共",samples:"张",actual:"实际",judged:"判定",missed:"漏检",falseAlarm:"误报",knownMiss:"已知漏检",total:"总量",ngRate:"NG 率",station:"机台 NG 率",topDefect:"Top 缺陷",loadFail:"加载失败",modelOff:"模型未加载"},
 en:{evalTitle:"Batch evaluation",acc:"Accuracy",rec:"NG recall",far:"False-alarm rate",miss:"Missed NG",predNg:"Pred NG",predOk:"Pred OK",actNg:"Actual NG",actOk:"Actual OK",perClass:"Samples per class",rerun:"Re-run",errSamples:"Misclassified",pickTitle:"Pick a sample image",logTitle:"Log analysis",sampleBtn:"Analyze sample",from:"From",to:"To",rangeBtn:"Analyze by time range",fileBtn:"Upload CSV",a1:"Service and model status",a2:"Batch evaluation on synthetic samples",a3:"Batch evaluation on your samples",a4:"Preset samples (incl. one known miss)",a5:"784 pixels → OK/NG probabilities",a6:"Analyze built-in sample",a7:"Analyze uploaded CSV",correct:"correct",ofTotal:"of",samples:"samples",actual:"actual",judged:"predicted",missed:"missed",falseAlarm:"false alarm",knownMiss:"known miss",total:"Total",ngRate:"NG rate",station:"Station NG rates",topDefect:"Top defects",loadFail:"Load failed",modelOff:"Model not loaded"}
};
var lang="zh";
function t(k){return I[lang][k]||k}
function applyLang(){
 document.querySelectorAll("[data-i]").forEach(function(el){el.textContent=t(el.getAttribute("data-i"))});
 document.getElementById("zhBtn").classList.toggle("on",lang==="zh");
 document.getElementById("enBtn").classList.toggle("on",lang==="en");
}
document.getElementById("zhBtn").onclick=function(){lang="zh";applyLang();renderVerdict()};
document.getElementById("enBtn").onclick=function(){lang="en";applyLang();renderVerdict()};
function pct(x){return (x*100).toFixed(1)+"%"}
function drawPx(cv,px){
 var ctx=cv.getContext("2d");cv.width=28;cv.height=28;
 var img=ctx.createImageData(28,28);
 for(var i=0;i<784;i++){var v=Math.max(0,Math.min(255,px[i]));img.data[i*4]=v;img.data[i*4+1]=v;img.data[i*4+2]=v;img.data[i*4+3]=255}
 ctx.putImageData(img,0,0);
}
function runEval(){
 var n=document.getElementById("nInput").value||200;
 var btn=document.getElementById("runEval");btn.disabled=true;
 document.getElementById("evalErr").textContent="";
 fetch("/api/evaluate/sample?n="+n).then(function(r){if(!r.ok)throw new Error(r.status);return r.json()}).then(function(d){
  var r=d.result;
  document.getElementById("kAcc").textContent=pct(r.accuracy);
  document.getElementById("kAccSub").textContent=r.correct+" / "+r.total+" "+t("samples");
  document.getElementById("kRec").textContent=pct(r.ngRecall);
  document.getElementById("kRecSub").textContent=r.trueNg+" / "+(r.trueNg+r.missedNg);
  document.getElementById("kFar").textContent=pct(r.falseAlarmRate);
  document.getElementById("kFarSub").textContent=r.falseAlarm+" / "+(r.falseAlarm+r.trueOk);
  document.getElementById("kMiss").textContent=r.missedNg;
  document.getElementById("kMissSub").textContent=t("ofTotal")+" "+r.total+" "+t("samples");
  document.getElementById("mTp").textContent=r.trueNg;
  document.getElementById("mFn").textContent=r.missedNg;
  document.getElementById("mFp").textContent=r.falseAlarm;
  document.getElementById("mTn").textContent=r.trueOk;
  var box=document.getElementById("errs");box.innerHTML="";
  (d.errors||[]).forEach(function(e){
   var w=document.createElement("div");w.className="err";
   var cv=document.createElement("canvas");drawPx(cv,e.pixels);w.appendChild(cv);
   var cap=document.createElement("div");cap.textContent=t("actual")+" "+e.actual+" → "+e.predicted;w.appendChild(cap);
   box.appendChild(w);
  });
  btn.disabled=false;
 }).catch(function(e){document.getElementById("evalErr").textContent=t("loadFail")+" ("+e.message+")";btn.disabled=false});
}
document.getElementById("runEval").onclick=runEval;
var lastVerdict=null;
function renderVerdict(){
 var v=document.getElementById("verdict");if(!lastVerdict){v.innerHTML="";return}
 var d=lastVerdict;
 var badge=d.predicted===d.label?'<span class="badge '+(d.predicted==="NG"?"b-ng":"b-ok")+'">'+t("correct")+'</span>'
   :'<span class="badge b-miss">'+(d.label==="NG"?t("missed"):t("falseAlarm"))+'</span>';
 v.innerHTML=t("actual")+" <b>"+d.label+"</b> · "+t("judged")+" <b>"+d.predicted+"</b> · NG "+pct(d.ng)+" / OK "+pct(d.ok)+" "+badge;
}
function loadSamples(){
 fetch("/api/samples/preset").then(function(r){if(!r.ok)throw new Error(r.status);return r.json()}).then(function(d){
  var box=document.getElementById("samples");box.innerHTML="";
  d.samples.forEach(function(s){
   var w=document.createElement("div");w.className="samp";
   var cv=document.createElement("canvas");drawPx(cv,s.pixels);w.appendChild(cv);
   var cap=document.createElement("div");cap.textContent=s.label+(s.knownMiss?" · "+t("knownMiss"):"");w.appendChild(cap);
   w.onclick=function(){
    document.querySelectorAll(".samp").forEach(function(x){x.classList.remove("sel")});w.classList.add("sel");
    fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pixels:s.pixels})})
     .then(function(r){return r.json()}).then(function(p){
      lastVerdict={label:s.label,predicted:p.label,ng:p.probabilities.ng,ok:p.probabilities.ok};renderVerdict();
     });
   };
   box.appendChild(w);
  });
 }).catch(function(e){document.getElementById("verdict").textContent=t("loadFail")+" ("+e.message+")"});
}
function renderLog(d){
 var out=document.getElementById("logOut");
 var html='<div class="kpis" style="margin-top:12px">'
  +'<div class="kpi"><b>'+d.total+'</b><span>'+t("total")+'</span></div>'
  +'<div class="kpi"><b>'+d.ngCount+'</b><span>NG</span></div>'
  +'<div class="kpi"><b>'+pct(d.ngRate)+'</b><span>'+t("ngRate")+'</span></div></div>';
 html+='<div class="bars"><div class="muted">'+t("station")+'</div>';
 (d.stations||[]).forEach(function(s){html+='<div class="bar"><span>'+s.station+'</span><div class="track"><div class="fill ng" style="width:'+(s.ngRate*100)+'%"></div></div><span>'+pct(s.ngRate)+'</span></div>'});
 html+='<div class="muted" style="margin-top:6px">'+t("topDefect")+'</div>';
 (d.topDefects||[]).forEach(function(s){html+='<div class="bar"><span>'+s.defect+'</span><div class="track"><div class="fill" style="width:'+(d.ngCount? s.count/d.ngCount*100:0)+'%"></div></div><span>'+s.count+'</span></div>'});
 html+='</div>';out.innerHTML=html;
}
function logFetch(url,opt){
 fetch(url,opt).then(function(r){if(!r.ok)throw new Error(r.status);return r.json()}).then(renderLog)
 .catch(function(e){document.getElementById("logOut").innerHTML='<div class="err-text">'+t("loadFail")+" ("+e.message+")</div>"});
}
document.getElementById("runSample").onclick=function(){logFetch("/api/analyze/sample?top="+document.getElementById("topN").value)};
document.getElementById("runRange").onclick=function(){
 var f=encodeURIComponent(document.getElementById("fromT").value),to=encodeURIComponent(document.getElementById("toT").value);
 logFetch("/api/analyze/sample?from="+f+"&to="+to+"&top="+document.getElementById("topN").value);
};
document.getElementById("runFile").onclick=function(){
 var f=document.getElementById("csvFile").files[0];if(!f)return;
 var fd=new FormData();fd.append("file",f);
 logFetch("/api/analyze/file?top="+document.getElementById("topN").value,{method:"POST",body:fd});
};
applyLang();runEval();loadSamples();
})();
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

/// <summary>
/// 批量验证：用带标注的样本批量跑推理，汇总准确率与混淆矩阵。
/// 这是模型上线前的标准动作——先验证达标，再逐张推理判定。
/// </summary>
app.MapGet("/api/evaluate/sample", (HttpRequest request, DefectModelService model) =>
{
    if (!model.IsLoaded)
        return Results.Json(new { error = "ONNX 模型未加载，无法验证。", detail = model.LoadError }, statusCode: StatusCodes.Status503ServiceUnavailable);

    var n = int.TryParse(request.Query["n"], out var parsed) ? Math.Clamp(parsed, 5, 500) : 100;
    var samples = SyntheticSamples.Generate(n, seed: 20261210);
    return Results.Ok(EvaluateSamples(samples, model));
});

/// <summary>
/// 预置样本图：4 张 OK、3 张判对的 NG、1 张已知漏检的 NG，供演示页点选看判定。
/// 漏检样本是当场从样本池里找出来的真实漏检，不是摆拍。
/// </summary>
app.MapGet("/api/samples/preset", (DefectModelService model) =>
{
    if (!model.IsLoaded)
        return Results.Json(new { error = "ONNX 模型未加载。", detail = model.LoadError }, statusCode: StatusCodes.Status503ServiceUnavailable);

    var pool = SyntheticSamples.Generate(120, seed: 777);
    var picked = new List<object>();
    var okCount = 0;
    var ngCount = 0;
    object? missed = null;

    foreach (var s in pool)
    {
        var (label, _, _) = model.PredictLabel(s.Pixels);
        var correct = label.Equals(s.Label, StringComparison.OrdinalIgnoreCase);
        if (correct && s.Label == "OK" && okCount < 4)
        {
            picked.Add(new { label = "OK", pixels = s.Pixels, knownMiss = false });
            okCount++;
        }
        else if (correct && s.Label == "NG" && ngCount < 3)
        {
            picked.Add(new { label = "NG", pixels = s.Pixels, knownMiss = false });
            ngCount++;
        }
        else if (!correct && s.Label == "NG" && missed is null)
        {
            missed = new { label = "NG", pixels = s.Pixels, knownMiss = true };
        }

        if (okCount == 4 && ngCount == 3 && missed is not null)
            break;
    }

    if (missed is not null)
        picked.Add(missed);

    return Results.Ok(new { samples = picked });
});

app.MapPost("/api/evaluate", (EvaluateRequest request, DefectModelService model) =>
{
    if (!model.IsLoaded)
        return Results.Json(new { error = "ONNX 模型未加载，无法验证。", detail = model.LoadError }, statusCode: StatusCodes.Status503ServiceUnavailable);

    if (request.Samples is null || request.Samples.Length == 0)
        return Results.BadRequest(new { error = "samples 不能为空：每条样本需包含 label（OK/NG）与 784 个像素。" });

    if (request.Samples.Length > 2000)
        return Results.BadRequest(new { error = "单次验证最多 2000 条样本。" });

    for (var i = 0; i < request.Samples.Length; i++)
    {
        var s = request.Samples[i];
        if (s.Pixels is null || s.Pixels.Length != 28 * 28)
            return Results.BadRequest(new { error = $"第 {i} 条样本的 pixels 必须是长度 784 的数组。" });
        if (!s.Label.Equals("OK", StringComparison.OrdinalIgnoreCase) && !s.Label.Equals("NG", StringComparison.OrdinalIgnoreCase))
            return Results.BadRequest(new { error = $"第 {i} 条样本的 label 只能是 OK 或 NG。" });
    }

    return Results.Ok(EvaluateSamples(request.Samples, model));
});

static object EvaluateSamples(IReadOnlyList<EvaluateSample> samples, DefectModelService model)
{
    var predictions = new List<LabeledPrediction>(samples.Count);
    var errors = new List<object>();

    foreach (var s in samples)
    {
        var (label, ok, ng) = model.PredictLabel(s.Pixels);
        predictions.Add(new LabeledPrediction(s.Label, label));

        // 只回传前 8 个判错样本的像素，前端画缩略图用；全量回传没必要且费流量。
        if (!label.Equals(s.Label, StringComparison.OrdinalIgnoreCase) && errors.Count < 8)
            errors.Add(new { actual = s.Label.ToUpperInvariant(), predicted = label, ok, ng, pixels = s.Pixels });
    }

    var r = ModelEvaluator.Evaluate(predictions);
    return new
    {
        result = r,
        errors,
        note = "样本为合成数据（亮斑=OK，亮斑+划痕/暗点=NG），与当前训练模型的数据分布一致；真实验证请用产线标注图走 POST /api/evaluate。",
    };
}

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

/// <summary>批量验证请求：带标注的样本集。</summary>
public sealed record EvaluateRequest(EvaluateSample[] Samples);

/// <summary>一条验证样本：真实标签 + 784 个灰度像素。</summary>
public sealed record EvaluateSample(string Label, float[] Pixels);

/// <summary>
/// 合成验证样本生成器，与 training/train_export_onnx.py 的数据分布一致：
/// OK = 平滑亮斑；NG = 亮斑 + 划痕线或暗点。固定种子保证结果可复现。
/// 真实项目里把这里换成产线标注图即可，验证逻辑不用改。
/// </summary>
public static class SyntheticSamples
{
    private const int Img = 28;

    public static List<EvaluateSample> Generate(int perClass, int seed)
    {
        var rng = new Random(seed);
        var samples = new List<EvaluateSample>(perClass * 2);

        for (var i = 0; i < perClass; i++)
            samples.Add(new EvaluateSample("OK", BaseBlob(rng)));

        for (var i = 0; i < perClass; i++)
        {
            var img = BaseBlob(rng);
            if (rng.NextDouble() < 0.5)
            {
                // 划痕：一条暗线
                var y0 = rng.Next(4, Img - 4);
                var slope = rng.NextDouble() * 0.8 - 0.4;
                for (var x = 0; x < Img; x++)
                {
                    var y = (int)(y0 + slope * (x - Img / 2));
                    if (y >= 0 && y < Img)
                        img[y * Img + x] = Math.Max(0f, img[y * Img + x] - (float)(0.5 + rng.NextDouble() * 0.4) * 255f);
                }
            }
            else
            {
                // 暗点：一块暗斑
                var cx = 6 + rng.NextDouble() * 16;
                var cy = 6 + rng.NextDouble() * 16;
                var r = 1.5 + rng.NextDouble() * 1.5;
                var drop = (float)(0.4 + rng.NextDouble() * 0.4) * 255f;
                for (var y = 0; y < Img; y++)
                for (var x = 0; x < Img; x++)
                    if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r)
                        img[y * Img + x] = Math.Clamp(img[y * Img + x] - drop, 0f, 255f);
            }
            samples.Add(new EvaluateSample("NG", img));
        }

        return samples;
    }

    private static float[] BaseBlob(Random rng)
    {
        var cx = 10 + rng.NextDouble() * 8;
        var cy = 10 + rng.NextDouble() * 8;
        var sigma = 3.5 + rng.NextDouble() * 2.5;
        var img = new float[Img * Img];

        for (var y = 0; y < Img; y++)
        for (var x = 0; x < Img; x++)
        {
            var blob = Math.Exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * sigma * sigma));
            var noise = (rng.NextDouble() - 0.5) * 0.06;
            img[y * Img + x] = (float)Math.Clamp(blob + noise, 0, 1) * 255f;
        }

        return img;
    }
}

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

    /// <summary>返回 (标签, OK 概率, NG 概率)。/api/predict 与批量验证共用同一条推理路径。</summary>
    public (string Label, double Ok, double Ng) PredictLabel(float[] pixels)
    {
        var result = PredictCore(pixels);
        return result;
    }

    public object Predict(float[] pixels)
    {
        var (label, ok, ng) = PredictCore(pixels);
        return new
        {
            label,
            probabilities = new { ok, ng },
            note = "演示模型由合成数据训练，仅用于跑通全流程；真实缺陷模型需用产线标注数据重新训练。",
        };
    }

    private (string Label, double Ok, double Ng) PredictCore(float[] pixels)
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
        return (labelIndex == 1 ? "NG" : "OK", probs[0], probs[1]);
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
