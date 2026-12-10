# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

**English** | [简体中文](README.zh-CN.md)

**Live demo:** http://43.142.96.215:8080/ (opens with the model evaluation result; no setup needed)

**Inspection logs in; NG rate, missed defects, and false alarms out, with the model scored on the spot** (C# / .NET 10).

I'm a machine-vision software engineer with 5 years of C#/.NET experience in new-energy battery manufacturing automation (50+ production lines shipped). This is my 0-to-1 engineering practice project: layered architecture (Core / App / Api / Tests), dependency injection, strongly-typed Options binding, and 18 xUnit tests. These are the parts a team framework usually provides; here they are rebuilt by hand.

## What it does

- **Log analysis**: reads inspection-log CSV files and reports total count, NG (defect) rate, per-station NG rates, and top defect reasons
- **Time-range queries**: NG Top-N within a time window, over the API (`?from=...&to=...&top=...`)
- **ONNX inference**: classifies 28×28 grayscale images as OK/NG through ONNX Runtime
- **Batch model evaluation**: scores a model on a labeled sample set: accuracy, NG recall, false-alarm rate, confusion matrix, and the first 8 misclassified samples with their pixels
- **Demo page**: the API root serves a page that runs the evaluation first, then lets you click preset samples (including one known missed NG) for single predictions

## Quick start

Requires the .NET 10 SDK.

Console:

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

API:

```bash
dotnet run --project src/VisionLogAnalyzer.Api
curl "http://localhost:8080/api/analyze/sample?top=10"
curl "http://localhost:8080/api/analyze/sample?from=2026-10-30%2008:00:03&to=2026-10-30%2008:00:07&top=10"
```

Then open http://localhost:8080/ for the demo page.

Docker:

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

Sample output (built-in 10 records): total 10, NG 5, NG rate 50.0%; per-station 60.0% / 50.0% / 33.3%; top defect: 划伤 (scratches, 2).

The bundled trained model is copied to the output directory at build time and loaded automatically. Set `MODEL_PATH` only to point the inference endpoints at a different ONNX model (PowerShell: `$env:MODEL_PATH = "path\to\model.onnx"` before `dotnet run`; bash: `MODEL_PATH=path/to/model.onnx dotnet run --project src/VisionLogAnalyzer.Api`). If no model file is found, the analyze endpoints still work, predict/evaluate/preset return 503, and `/health` reports the model as not loaded.

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Demo page (evaluation first, then preset samples) |
| `GET /health` | Service and ONNX model status |
| `GET /api/analyze/sample` | Analyze the built-in 10-record sample |
| `POST /api/analyze` | CSV text in the request body → JSON analysis |
| `POST /api/analyze/file` | Multipart CSV upload → JSON analysis |
| `POST /api/predict` | 784 grayscale pixels (28×28, 0–255 or 0–1) → ONNX OK/NG probabilities |
| `GET /api/evaluate/sample?n=200` | Batch-evaluate the model on synthetic labeled samples (n per class; 200 → 400 samples) |
| `POST /api/evaluate` | Batch-evaluate on your own labeled sample set (`{samples:[{label,pixels}]}`) |
| `GET /api/samples/preset` | Preset sample images for the demo page (with the bundled model: 4 OK, 3 NG, 1 missed NG found at request time) |

All analyze endpoints accept `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` for time-range NG Top-N queries. Records whose timestamp cannot be parsed are excluded when a range is given. Malformed `from`/`to` values (or `from` later than `to`) return HTTP 400.

## Using your own data

**Logs:** point `VisionLog:InputPath` in `src/VisionLogAnalyzer.App/appsettings.json` at your file, or pass a path:

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV columns: `timestamp,station,result,defect`. The parser handles double-quoted fields (embedded commas do not split a field) and skips malformed rows instead of failing the whole report.

**Model evaluation:** label your images OK/NG, convert them to 28×28 grayscale pixel arrays, and post them to `/api/evaluate`. It returns accuracy, NG recall, false-alarm rate, the confusion matrix, and the first 8 misclassified samples with their pixels, so you can see what the model missed (up to 2000 samples per call; each needs label OK/NG and 784 pixels).

## AI pipeline (train → export → infer)

`training/train_export_onnx.py` trains a small CNN in PyTorch on synthetic 28×28 defect images (bright blob = OK; blob plus a dark scratch or spot = NG), exports ONNX with IR pinned to 8 (for ONNX Runtime compatibility), and verifies it with ONNX Runtime when available. The C# `/api/predict` endpoint loads the same file through ONNX Runtime. Training stays in Python; deployment needs no Python.

`models/defect-cnn.onnx` is the trained export of that script. Measured results on synthetic data: 96.7% accuracy on the held-out set; 97.2% accuracy, 94.5% NG recall, 0% false alarms (11 of 200 NG missed) on 400 fresh samples through `/api/evaluate/sample`. For production use, retrain on labeled line data; the endpoint and evaluation logic stay the same.

## Project layout

| Project | Responsibility |
|---|---|
| `VisionLogAnalyzer.Core` | Pure logic: CSV parsing, NG analysis (incl. time-range filtering), model-evaluation metrics, report formatting. No file or console I/O |
| `VisionLogAnalyzer.App` | Console entry point, composition only: reads config, registers DI, runs the report |
| `VisionLogAnalyzer.Api` | Minimal API: analysis endpoints, ONNX inference, batch model evaluation, demo page, Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit tests, 18 cases covering CSV parsing, analysis logic, time-range filtering, and evaluation metrics |
| `training/` | PyTorch training → ONNX export script |
| `models/` | Trained ONNX defect-classification model |

## Engineering concepts practiced

1. **Composition root**: the console `Program.cs` only registers services and starts `ReportRunner`; dependencies arrive through constructors (API handlers take them as parameters), so Core logic can be constructed directly in tests.
2. **Options pattern** (console app): the `VisionLog` section of `appsettings.json` binds to the strongly-typed `VisionLogOptions`, read via `IOptions<T>`.
3. **Testable pure logic**: `LogAnalyzer.Analyze` takes a record list and returns statistics with no side effects; a secondary sort key keeps output stable so assertions are not flaky.
4. **Payoff of layering**: the API only added a time-range overload to Core; console and API share one analysis implementation in Core, covered by the Core test suite. The evaluation metrics landed the same way, as pure Core logic behind two endpoints.
5. **Training/deployment decoupling**: PyTorch trains, ONNX carries the model, C# infers. A failed model load degrades to 503 on the inference endpoints instead of taking the analysis endpoints down.

## Honest scope

A learning practice project. The sample logs and training images are synthetic, and the model is trained on those images, so the numbers above describe synthetic data, not a production line. The tool analyzes logs that a vision system already judged; it does not inspect product images itself beyond the 28×28 demo classifier. GitHub Actions builds and runs `dotnet test` on every push.

## License

[MIT](LICENSE)
