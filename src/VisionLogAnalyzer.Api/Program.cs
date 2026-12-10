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
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VisionLogAnalyzer</title>
<style>
.vla{--bg:#F4F6F9;--card:#FFFFFF;--border:#D9E0E8;--fg:#16202E;--muted:#5C6B7D;--accent:#2563EB;--accent-bg:#EFF4FE;--ok:#15803D;--ok-bg:#EDF7F0;--ng:#DC2626;--ng-bg:#FDECEC;--amber:#B45309;--mono:ui-monospace,"Cascadia Code",Consolas,monospace;--sans:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  background:var(--bg);color:var(--fg);font-family:var(--sans);line-height:1.55;margin:0;padding:0 0 48px;min-height:100vh}
.vla *{box-sizing:border-box}
.vla a{color:var(--accent);text-decoration:none}
.vla a:hover{text-decoration:underline}
.vla .wrap{max-width:1024px;margin:0 auto;padding:0 20px}
.vla header{background:#16202E;color:#F1F5F9;padding:18px 0;margin-bottom:22px}
.vla header .wrap{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.vla h1{font-size:19px;margin:0;font-weight:650;color:#F1F5F9}
.vla .sub{font-size:12.5px;color:#9FB0C3;margin-top:1px}
.vla .spacer{flex:1}
.vla .pill{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border:1px solid #33475F;border-radius:999px;font-size:12.5px;color:#C7D3E2;background:#1D2B3D}
.vla .dot{width:8px;height:8px;border-radius:50%;background:#F59E0B;flex:none}
.vla .dot.ok{background:#22C55E}.vla .dot.bad{background:#EF4444}
.vla .langbtn{cursor:pointer;background:#1D2B3D;color:#C7D3E2;border:1px solid #33475F;border-radius:999px;padding:5px 11px;font-size:12.5px}
.vla .langbtn:hover{color:#fff}
.vla h2{font-size:15px;margin:0 0 12px;font-weight:650;color:var(--fg)}
.vla .kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px}
.vla .kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.vla .kpi .label{font-size:12px;color:var(--muted)}
.vla .kpi .value{font-size:28px;font-weight:700;font-family:var(--mono);margin-top:2px;color:var(--fg)}
.vla .kpi .value.ng{color:var(--ng)}.vla .kpi .value.rate{color:var(--amber)}
.vla .kpi .sub2{font-size:12px;color:var(--muted)}
.vla .meter{height:5px;border-radius:3px;background:#E8EDF3;margin-top:9px;overflow:hidden}
.vla .meter i{display:block;height:100%;background:var(--ng);transition:width .4s ease}
.vla .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
.vla .card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px 18px}
.vla .bar-row{display:grid;grid-template-columns:110px 1fr 82px;gap:10px;align-items:center;padding:6px 0;font-size:13px;color:var(--fg)}
.vla .bar-name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vla .bar-track{height:9px;background:#E8EDF3;border-radius:5px;overflow:hidden}
.vla .bar-fill{height:100%;border-radius:5px;transition:width .4s ease}
.vla .bar-fill.station{background:var(--accent)}
.vla .bar-fill.defect{background:var(--ng)}
.vla .bar-num{font-family:var(--mono);font-size:12px;color:var(--muted);text-align:right}
.vla .bar-num b{color:var(--fg)}
.vla .empty{color:var(--muted);font-size:13px;padding:10px 0}
.vla .controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px}
.vla .field label{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}
.vla .field input{width:100%;background:#fff;border:1px solid var(--border);border-radius:8px;color:var(--fg);padding:8px 9px;font-size:13px;font-family:var(--mono)}
.vla .field input:focus,.vla textarea:focus{outline:2px solid rgba(37,99,235,.4);outline-offset:1px}
.vla button{cursor:pointer;border-radius:8px;border:1px solid transparent;padding:9px 16px;font-size:13.5px;font-family:var(--sans);font-weight:600}
.vla button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.vla button:disabled{opacity:.55;cursor:wait}
.vla .btn-primary{background:var(--accent);color:#fff}
.vla .btn-primary:hover{background:#1D4FD1}
.vla .btn-ghost{background:#fff;border-color:var(--border);color:var(--fg)}
.vla .btn-ghost:hover{border-color:var(--accent);color:var(--accent)}
.vla .btnrow{display:flex;gap:9px;flex-wrap:wrap;align-items:center}
.vla textarea{width:100%;min-height:92px;background:#fff;border:1px solid var(--border);border-radius:8px;color:var(--fg);padding:9px;font-family:var(--mono);font-size:12.5px;resize:vertical}
.vla .drop{border:1.5px dashed #B9C6D6;border-radius:9px;padding:15px;text-align:center;color:var(--muted);font-size:13px;cursor:pointer;background:#FBFCFE}
.vla .drop:hover,.vla .drop.over{border-color:var(--accent);background:var(--accent-bg);color:var(--fg)}
.vla .drop small{font-family:var(--mono);font-size:11.5px}
.vla .predict-wrap{display:flex;gap:16px;flex-wrap:wrap}
.vla canvas#pad{width:224px;height:224px;background:#000;border:1px solid var(--border);border-radius:9px;touch-action:none;cursor:crosshair;flex:none}
.vla .predict-side{flex:1;min-width:220px}
.vla .verdict{font-family:var(--mono);font-size:14px;padding:11px 13px;border-radius:8px;background:#F7F9FC;border:1px solid var(--border);color:var(--fg);margin-bottom:11px;min-height:46px}
.vla .verdict .ok{color:var(--ok);font-weight:700}
.vla .verdict .ng{color:var(--ng);font-weight:700}
.vla .prob{display:grid;grid-template-columns:32px 1fr 56px;gap:9px;align-items:center;font-size:12.5px;font-family:var(--mono);margin:6px 0;color:var(--muted)}
.vla pre{background:#0F172A;border-radius:9px;padding:13px;overflow:auto;font-size:12.5px;font-family:var(--mono);color:#A7F3C9;max-height:290px;white-space:pre-wrap;word-break:break-word;margin:0}
.vla table{width:100%;border-collapse:collapse;font-size:13px;color:var(--fg)}
.vla th,.vla td{text-align:left;padding:8px 9px;border-bottom:1px solid #E8EDF3;vertical-align:top}
.vla th{color:var(--muted);font-weight:600;font-size:12px}
.vla .method{font-family:var(--mono);font-weight:700;font-size:11.5px;padding:2px 7px;border-radius:5px}
.vla .method.get{background:var(--accent-bg);color:var(--accent)}
.vla .method.post{background:var(--ok-bg);color:var(--ok)}
.vla code{font-family:var(--mono);font-size:12.5px;color:var(--fg)}
.vla .status{font-size:12.5px;color:var(--muted)}
.vla .status.err{color:var(--ng)}
.vla .eval-kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px}
.vla .matrix{border-collapse:collapse;font-size:13px}
.vla .matrix th,.vla .matrix td{border:1px solid var(--border);padding:9px 12px;text-align:center}
.vla .matrix th{background:#F7F9FC;color:var(--muted);font-weight:600}
.vla .matrix td{font-family:var(--mono);font-size:16px;color:var(--fg)}
.vla .matrix td.good{background:var(--ok-bg)}
.vla .matrix td.bad{background:var(--ng-bg)}
.vla .thumbs{display:flex;gap:10px;flex-wrap:wrap;margin-top:10px}
.vla .thumb{text-align:center;font-size:11px;color:var(--muted);font-family:var(--mono)}
.vla .thumb canvas{width:56px;height:56px;border:1px solid var(--border);border-radius:6px;image-rendering:pixelated;background:#000}
.vla footer{color:var(--muted);font-size:12.5px;margin-top:20px;display:flex;gap:14px;flex-wrap:wrap}
@media (max-width:820px){.vla .kpis,.vla .eval-kpis{grid-template-columns:repeat(2,1fr)}.vla .grid{grid-template-columns:1fr}.vla .controls{grid-template-columns:repeat(2,1fr)}}
@media (max-width:480px){.vla .controls{grid-template-columns:1fr}.vla .bar-row{grid-template-columns:88px 1fr 72px}}
@media (prefers-reduced-motion:reduce){.vla *{transition:none!important}}
</style>
</head>
<body>
<div class="vla">
<header>
  <div class="wrap">
    <div>
      <h1>VisionLogAnalyzer</h1>
      <div class="sub">C# / .NET Minimal API · ONNX Runtime</div>
    </div>
    <div class="spacer"></div>
    <span class="pill"><span class="dot" id="healthDot"></span><span id="healthText">…</span></span>
    <button class="langbtn" id="langBtn" type="button">EN</button>
    <a class="pill" href="https://github.com/PolarisNi/VisionLogAnalyzer" target="_blank" rel="noopener">GitHub ↗</a>
  </div>
</header>

<div class="wrap">
<section class="kpis">
  <div class="kpi"><div class="label" data-i18n="kTotal">检测总量</div><div class="value" id="kTotal">–</div><div class="sub2" id="kTotalSub">—</div></div>
  <div class="kpi"><div class="label" data-i18n="kNg">NG 数量</div><div class="value ng" id="kNg">–</div><div class="sub2" id="kNgSub">—</div></div>
  <div class="kpi"><div class="label" data-i18n="kRate">NG 率</div><div class="value rate" id="kRate">–</div><div class="meter"><i id="kRateMeter" style="width:0%"></i></div></div>
  <div class="kpi"><div class="label" data-i18n="kTop">缺陷第一位</div><div class="value" id="kTop" style="font-size:21px;padding-top:5px">–</div><div class="sub2" id="kTopSub">—</div></div>
</section>

<div class="grid">
  <section class="card">
    <h2 data-i18n="stationTitle">各机台 NG 率</h2>
    <div id="stations"><div class="empty">—</div></div>
  </section>
  <section class="card">
    <h2 data-i18n="defectTitle">缺陷排行</h2>
    <div id="defects"><div class="empty">—</div></div>
  </section>
</div>

<section class="card" style="margin-bottom:12px">
  <h2 data-i18n="runTitle">分析</h2>
  <div class="controls">
    <div class="field"><label for="from">from</label><input id="from" type="datetime-local" step="1"></div>
    <div class="field"><label for="to">to</label><input id="to" type="datetime-local" step="1"></div>
    <div class="field"><label for="top">top</label><input id="top" type="number" min="0" max="50" value="3"></div>
    <div class="field"><label>&nbsp;</label><button class="btn-primary" id="runSample" type="button" style="width:100%" data-i18n="runSample">样例数据</button></div>
  </div>
  <div class="grid" style="margin:0">
    <div>
      <div class="drop" id="drop" role="button" tabindex="0"><span data-i18n="dropText">拖入 CSV 文件，或点击选择</span><br><small>timestamp,station,result,defect</small></div>
      <input type="file" id="file" accept=".csv,text/csv" hidden>
    </div>
    <div>
      <textarea id="csvText" spellcheck="false" placeholder="timestamp,station,result,defect"></textarea>
      <div class="btnrow" style="margin-top:8px"><button class="btn-ghost" id="runPaste" type="button" data-i18n="runPaste">分析文本</button><span class="status" id="runStatus"></span></div>
    </div>
  </div>
</section>

<div class="grid">
  <section class="card">
    <h2 data-i18n="predictTitle">ONNX 推理（28×28）</h2>
    <div class="predict-wrap">
      <canvas id="pad" width="224" height="224"></canvas>
      <div class="predict-side">
        <div class="verdict" id="verdict">—</div>
        <div class="prob"><span>OK</span><div class="bar-track"><div class="bar-fill" id="pOk" style="background:var(--ok);width:0%"></div></div><span id="pOkNum">–</span></div>
        <div class="prob"><span>NG</span><div class="bar-track"><div class="bar-fill" id="pNg" style="background:var(--ng);width:0%"></div></div><span id="pNgNum">–</span></div>
        <div class="btnrow" style="margin-top:12px">
          <button class="btn-primary" id="predict" type="button" data-i18n="predictBtn">推理</button>
          <button class="btn-ghost" id="fillWhite" type="button" data-i18n="fillWhite">全白</button>
          <button class="btn-ghost" id="clearPad" type="button" data-i18n="clearPad">清空</button>
        </div>
      </div>
    </div>
  </section>
  <section class="card">
    <h2 data-i18n="reportTitle">报告</h2>
    <pre id="report">—</pre>
  </section>
</div>

<section class="card" style="margin-bottom:12px">
  <h2 data-i18n="evalTitle">批量验证</h2>
  <div class="controls">
    <div class="field"><label for="evalN" data-i18n="evalNLabel">每类样本数</label><input id="evalN" type="number" min="5" max="500" value="100"></div>
    <div class="field"><label>&nbsp;</label><button class="btn-primary" id="runEval" type="button" style="width:100%" data-i18n="runEval">运行验证</button></div>
    <div class="field"><label>&nbsp;</label><span class="status" id="evalStatus"></span></div>
  </div>
  <div class="eval-kpis">
    <div class="kpi"><div class="label" data-i18n="evAccuracy">准确率</div><div class="value" id="evAccuracy">–</div><div class="sub2" id="evCorrect">—</div></div>
    <div class="kpi"><div class="label" data-i18n="evRecall">NG 检出率</div><div class="value" id="evRecall" style="color:var(--ok)">–</div><div class="sub2" id="evMiss">—</div></div>
    <div class="kpi"><div class="label" data-i18n="evFalseAlarm">误报率</div><div class="value" id="evFalseAlarm" style="color:var(--amber)">–</div><div class="sub2" id="evFaCount">—</div></div>
    <div class="kpi"><div class="label" data-i18n="evPrecision">NG 精确率</div><div class="value" id="evPrecision">–</div><div class="sub2" id="evTotal">—</div></div>
  </div>
  <div class="grid" style="margin:0">
    <div>
      <table class="matrix" id="matrix">
        <tr><th></th><th data-i18n="predOk">判 OK</th><th data-i18n="predNg">判 NG</th></tr>
        <tr><th data-i18n="actualOk">真 OK</th><td class="good" id="mTn">–</td><td class="bad" id="mFp">–</td></tr>
        <tr><th data-i18n="actualNg">真 NG</th><td class="bad" id="mFn">–</td><td class="good" id="mTp">–</td></tr>
      </table>
    </div>
    <div>
      <div style="font-size:12.5px;color:var(--muted)" data-i18n="errTitle">判错样本（前 8 个）</div>
      <div class="thumbs" id="thumbs"><span class="empty">—</span></div>
    </div>
  </div>
</section>

<section class="card">
  <h2 data-i18n="apiTitle">接口</h2>
  <table>
    <tr><th data-i18n="thMethod">方法</th><th data-i18n="thPath">路径</th><th data-i18n="thDesc">说明</th></tr>
    <tr><td><span class="method get">GET</span></td><td><code>/health</code></td><td data-i18n="apiHealth">服务与模型状态</td></tr>
    <tr><td><span class="method get">GET</span></td><td><code>/api/analyze/sample</code></td><td data-i18n="apiSample">样例日志分析</td></tr>
    <tr><td><span class="method post">POST</span></td><td><code>/api/analyze</code></td><td data-i18n="apiAnalyze">请求体为 CSV 文本</td></tr>
    <tr><td><span class="method post">POST</span></td><td><code>/api/analyze/file</code></td><td data-i18n="apiFile">上传 CSV 文件</td></tr>
    <tr><td><span class="method post">POST</span></td><td><code>/api/predict</code></td><td data-i18n="apiPredict">784 个灰度像素 → OK / NG 概率</td></tr>
    <tr><td><span class="method get">GET</span></td><td><code>/api/evaluate/sample?n=100</code></td><td data-i18n="apiEvalSample">合成标注样本批量验证</td></tr>
    <tr><td><span class="method post">POST</span></td><td><code>/api/evaluate</code></td><td data-i18n="apiEvaluate">提交带标注样本集，返回准确率与混淆矩阵</td></tr>
  </table>
</section>

<footer>
  <span>VisionLogAnalyzer v0.2.0 · MIT</span>
  <a href="https://github.com/PolarisNi/VisionLogAnalyzer" target="_blank" rel="noopener">github.com/PolarisNi/VisionLogAnalyzer</a>
</footer>
</div>
</div>

<script>
const I18N={
zh:{kTotal:"检测总量",kNg:"NG 数量",kRate:"NG 率",kTop:"缺陷第一位",stationTitle:"各机台 NG 率",defectTitle:"缺陷排行",runTitle:"分析",runSample:"样例数据",dropText:"拖入 CSV 文件，或点击选择",runPaste:"分析文本",predictTitle:"ONNX 推理（28×28）",predictBtn:"推理",fillWhite:"全白",clearPad:"清空",reportTitle:"报告",apiTitle:"接口",thMethod:"方法",thPath:"路径",thDesc:"说明",apiHealth:"服务与模型状态",apiSample:"样例日志分析",apiAnalyze:"请求体为 CSV 文本",apiFile:"上传 CSV 文件",apiPredict:"784 个灰度像素 → OK / NG 概率",healthOk:"服务正常",modelOn:"模型已加载",modelOff:"模型未加载",running:"请求中…",done:"完成",failed:"请求失败",times:"次",stations:"个机台",noNg:"无 NG",predictFail:"推理失败",judged:"判定",evalTitle:"批量验证",evalNLabel:"每类样本数",runEval:"运行验证",evAccuracy:"准确率",evRecall:"NG 检出率",evFalseAlarm:"误报率",evPrecision:"NG 精确率",predOk:"判 OK",predNg:"判 NG",actualOk:"真 OK",actualNg:"真 NG",errTitle:"判错样本（前 8 个）",apiEvalSample:"合成标注样本批量验证",apiEvaluate:"提交带标注样本集，返回准确率与混淆矩阵",correctOf:"判对",missed:"漏检",faCount:"误报",samples:"个样本"},
en:{kTotal:"Total",kNg:"NG",kRate:"NG rate",kTop:"Top defect",stationTitle:"NG rate by station",defectTitle:"Defect ranking",runTitle:"Analyze",runSample:"Sample data",dropText:"Drop a CSV file, or click to choose",runPaste:"Analyze text",predictTitle:"ONNX inference (28×28)",predictBtn:"Infer",fillWhite:"White",clearPad:"Clear",reportTitle:"Report",apiTitle:"API",thMethod:"Method",thPath:"Path",thDesc:"Description",apiHealth:"Service and model status",apiSample:"Sample log analysis",apiAnalyze:"CSV text as request body",apiFile:"Upload a CSV file",apiPredict:"784 grayscale pixels → OK / NG probabilities",healthOk:"Up",modelOn:"model loaded",modelOff:"model not loaded",running:"Requesting…",done:"Done",failed:"Request failed",times:"×",stations:"stations",noNg:"No NG",predictFail:"Inference failed",judged:"Verdict",evalTitle:"Batch evaluation",evalNLabel:"Samples per class",runEval:"Run evaluation",evAccuracy:"Accuracy",evRecall:"NG recall",evFalseAlarm:"False-alarm rate",evPrecision:"NG precision",predOk:"Pred OK",predNg:"Pred NG",actualOk:"Actual OK",actualNg:"Actual NG",errTitle:"Misclassified (first 8)",apiEvalSample:"Batch-evaluate on synthetic labeled samples",apiEvaluate:"Submit a labeled sample set, get accuracy and confusion matrix",correctOf:"correct",missed:"missed",faCount:"false alarms",samples:"samples"}
};
let lang="zh";
try{lang=localStorage.getItem("vla-lang")||"zh"}catch(e){}
function t(k){return (I18N[lang]&&I18N[lang][k])||I18N.zh[k]||k}
function applyLang(){
  document.documentElement.lang=lang==="zh"?"zh-CN":"en";
  document.querySelectorAll("[data-i18n]").forEach(el=>{el.textContent=t(el.dataset.i18n)});
  document.getElementById("langBtn").textContent=lang==="zh"?"EN":"中文";
  try{localStorage.setItem("vla-lang",lang)}catch(e){}
  if(lastResult)render(lastResult); checkHealth();
}
document.getElementById("langBtn").addEventListener("click",()=>{lang=lang==="zh"?"en":"zh";applyLang()});

const $=id=>document.getElementById(id);
let lastResult=null;

async function checkHealth(){
  try{
    const r=await fetch("/health");const j=await r.json();
    $("healthDot").className="dot "+(j.modelLoaded?"ok":"bad");
    $("healthText").textContent=t("healthOk")+" · "+(j.modelLoaded?t("modelOn"):t("modelOff"));
  }catch(e){$("healthDot").className="dot bad";$("healthText").textContent=t("failed")}
}

function rangeQuery(){
  const p=new URLSearchParams();
  const f=$("from").value,to=$("to").value,top=$("top").value;
  if(f)p.set("from",f.replace("T"," "));
  if(to)p.set("to",to.replace("T"," "));
  if(top!=="")p.set("top",top);
  const s=p.toString();return s?"?"+s:"";
}

function render(j){
  const r=j.result;lastResult=j;
  $("kTotal").textContent=r.total;
  $("kTotalSub").textContent=(r.byStation?r.byStation.length:0)+" "+t("stations");
  $("kNg").textContent=r.ngCount;
  $("kNgSub").textContent=r.total?((r.ngCount/r.total*100).toFixed(1)+"%"):"—";
  $("kRate").textContent=(r.ngRate*100).toFixed(1)+"%";
  $("kRateMeter").style.width=(r.ngRate*100)+"%";
  const top=r.topDefects&&r.topDefects[0];
  $("kTop").textContent=top?top.defect:"—";
  $("kTopSub").textContent=top?(top.count+" "+t("times")):t("noNg");
  const maxRate=Math.max(0.0001,...(r.byStation||[]).map(s=>s.ngRate));
  $("stations").innerHTML=(r.byStation&&r.byStation.length)?r.byStation.map(s=>
    `<div class="bar-row"><span class="bar-name" title="${esc(s.station)}">${esc(s.station)}</span><div class="bar-track"><div class="bar-fill station" style="width:${(s.ngRate/maxRate*100).toFixed(1)}%"></div></div><span class="bar-num"><b>${(s.ngRate*100).toFixed(1)}%</b> ${s.ngCount}/${s.total}</span></div>`).join("")
    :`<div class="empty">—</div>`;
  const maxCount=Math.max(1,...(r.topDefects||[]).map(d=>d.count));
  $("defects").innerHTML=(r.topDefects&&r.topDefects.length)?r.topDefects.map(d=>
    `<div class="bar-row"><span class="bar-name" title="${esc(d.defect)}">${esc(d.defect)}</span><div class="bar-track"><div class="bar-fill defect" style="width:${(d.count/maxCount*100).toFixed(1)}%"></div></div><span class="bar-num"><b>${d.count}</b> ${t("times")}</span></div>`).join("")
    :`<div class="empty">${t("noNg")}</div>`;
  $("report").textContent=j.report||JSON.stringify(j,null,2);
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}

async function run(fetchFn){
  const st=$("runStatus");st.className="status";st.textContent=t("running");
  $("runSample").disabled=true;
  try{
    const r=await fetchFn();const j=await r.json();
    if(!r.ok)throw new Error(j.error||("HTTP "+r.status));
    render(j);st.textContent=t("done");
  }catch(e){st.className="status err";st.textContent=t("failed")+"："+e.message}
  $("runSample").disabled=false;
}
$("runSample").addEventListener("click",()=>run(()=>fetch("/api/analyze/sample"+rangeQuery())));
$("runPaste").addEventListener("click",()=>run(()=>fetch("/api/analyze"+rangeQuery(),{method:"POST",headers:{"Content-Type":"text/plain"},body:$("csvText").value})));
const drop=$("drop"),fileInput=$("file");
drop.addEventListener("click",()=>fileInput.click());
drop.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();fileInput.click()}});
["dragover","dragenter"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add("over")}));
["dragleave","drop"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove("over")}));
drop.addEventListener("drop",e=>{const f=e.dataTransfer.files[0];if(f)upload(f)});
fileInput.addEventListener("change",()=>{if(fileInput.files[0])upload(fileInput.files[0])});
function upload(f){const fd=new FormData();fd.append("file",f);run(()=>fetch("/api/analyze/file"+rangeQuery(),{method:"POST",body:fd}))}

const pad=$("pad"),ctx=pad.getContext("2d");
ctx.fillStyle="#000";ctx.fillRect(0,0,224,224);
let drawing=false;
function pos(e){const r=pad.getBoundingClientRect();return{x:(e.clientX-r.left)*224/r.width,y:(e.clientY-r.top)*224/r.height}}
pad.addEventListener("pointerdown",e=>{drawing=true;pad.setPointerCapture(e.pointerId);paint(e)});
pad.addEventListener("pointermove",e=>{if(drawing)paint(e)});
pad.addEventListener("pointerup",()=>drawing=false);
function paint(e){const p=pos(e);ctx.fillStyle="#fff";ctx.beginPath();ctx.arc(p.x,p.y,11,0,Math.PI*2);ctx.fill()}
$("clearPad").addEventListener("click",()=>{ctx.fillStyle="#000";ctx.fillRect(0,0,224,224)});
$("fillWhite").addEventListener("click",()=>{ctx.fillStyle="#fff";ctx.fillRect(0,0,224,224)});
$("predict").addEventListener("click",async()=>{
  const small=document.createElement("canvas");small.width=28;small.height=28;
  const sctx=small.getContext("2d");sctx.drawImage(pad,0,0,28,28);
  const data=sctx.getImageData(0,0,28,28).data;const pixels=[];
  for(let i=0;i<784;i++)pixels.push(data[i*4]);
  const v=$("verdict");v.textContent=t("running");
  try{
    const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({pixels})});
    const j=await r.json();
    if(!r.ok)throw new Error(j.error||("HTTP "+r.status));
    const ok=j.probabilities.ok,ng=j.probabilities.ng;
    $("pOk").style.width=(ok*100)+"%";$("pNg").style.width=(ng*100)+"%";
    $("pOkNum").textContent=(ok*100).toFixed(1)+"%";$("pNgNum").textContent=(ng*100).toFixed(1)+"%";
    v.innerHTML=t("judged")+"：<span class=\""+(j.label==="NG"?"ng":"ok")+"\">"+j.label+"</span> · OK "+(ok*100).toFixed(1)+"% / NG "+(ng*100).toFixed(1)+"%";
  }catch(e){v.textContent=t("predictFail")+"："+e.message}
});

$("runEval").addEventListener("click",async()=>{
  const st=$("evalStatus");st.className="status";st.textContent=t("running");
  $("runEval").disabled=true;
  try{
    const n=Math.min(500,Math.max(5,parseInt($("evalN").value)||100));
    const r=await fetch("/api/evaluate/sample?n="+n);const j=await r.json();
    if(!r.ok)throw new Error(j.error||("HTTP "+r.status));
    const e=j.result;
    $("evAccuracy").textContent=(e.accuracy*100).toFixed(1)+"%";
    $("evCorrect").textContent=e.correct+"/"+e.total+" "+t("correctOf");
    $("evRecall").textContent=(e.ngRecall*100).toFixed(1)+"%";
    $("evMiss").textContent=t("missed")+" "+e.missedNg;
    $("evFalseAlarm").textContent=(e.falseAlarmRate*100).toFixed(1)+"%";
    $("evFaCount").textContent=t("faCount")+" "+e.falseAlarm;
    $("evPrecision").textContent=(e.ngPrecision*100).toFixed(1)+"%";
    $("evTotal").textContent=e.total+" "+t("samples");
    $("mTn").textContent=e.trueOk;$("mFp").textContent=e.falseAlarm;
    $("mFn").textContent=e.missedNg;$("mTp").textContent=e.trueNg;
    const th=$("thumbs");th.innerHTML="";
    (j.errors||[]).forEach(err=>{
      const d=document.createElement("div");d.className="thumb";
      const c=document.createElement("canvas");c.width=28;c.height=28;
      const cx=c.getContext("2d");const img=cx.createImageData(28,28);
      err.pixels.forEach((p,i)=>{const v=p>1.5?p:p*255;img.data[i*4]=v;img.data[i*4+1]=v;img.data[i*4+2]=v;img.data[i*4+3]=255});
      cx.putImageData(img,0,0);
      d.appendChild(c);
      const cap=document.createElement("div");cap.textContent=err.actual+"→"+err.predicted;d.appendChild(cap);
      th.appendChild(d);
    });
    if(!(j.errors||[]).length)th.innerHTML='<span class="empty">—</span>';
    st.textContent=t("done");
  }catch(err){st.className="status err";st.textContent=t("failed")+"："+err.message}
  $("runEval").disabled=false;
});

applyLang();
run(()=>fetch("/api/analyze/sample"));
</script>
</body>
</html>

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
        note = "样本为合成数据（亮斑=OK，亮斑+划痕/暗点=NG），与冒烟模型训练分布一致；真实验证请用产线标注图走 POST /api/evaluate。",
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
