# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

**English** | [简体中文](README.zh-CN.md)

**Live demo:** http://43.142.96.215:8080/ (opens with the model evaluation result; no setup needed)

**Inspection logs in; NG rate, missed defects, and false alarms out, with the model scored on the spot** (C# / .NET 10). A console app and an HTTP API share one tested Core library: log analysis with time-range NG Top-N queries, ONNX inference, and batch model evaluation with a confusion matrix.

I'm a machine-vision software engineer with 5 years of C#/.NET experience in new-energy battery manufacturing automation (50+ production lines shipped). This is my 0-to-1 engineering practice project: layered architecture (Core / App / Api / Tests), dependency injection, strongly-typed Options binding, and 18 xUnit tests. These are the parts a team framework usually provides; here they are rebuilt by hand.

## Quick start

Console (M1):

```bash
dotnet run --project src/VisionLogAnalyzer.App
dotnet test
```

API (M2):

```bash
dotnet run --project src/VisionLogAnalyzer.Api
curl "http://localhost:8080/api/analyze/sample?top=10"
curl "http://localhost:8080/api/analyze/sample?from=2026-10-30%2008:00:03&to=2026-10-30%2008:00:07&top=10"
```

Open http://localhost:8080/ for the demo page. The first screen runs the batch evaluation and shows accuracy, NG recall, false-alarm rate, the confusion matrix, and the misclassified samples. Below it, preset sample images can be clicked to see a single prediction, including one known missed NG.

(The bundled trained model is copied to the output directory at build time and loaded automatically, so no environment variable is needed. Set `MODEL_PATH` only to point `/api/predict` at a different ONNX model: `$env:MODEL_PATH = "path\to\model.onnx"` in PowerShell, `MODEL_PATH=path/to/model.onnx` in bash. If no model file is found, the analyze endpoints still work and `/health` reports the model as not loaded.)

Sample output (10 records): total 10, NG 5, NG rate 50.0%; per-station 60.0% / 50.0% / 33.3%; top defect: scratches (2).

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Service and ONNX model status |
| `GET /api/analyze/sample` | Analyze the built-in 10-record sample (smoke test) |
| `POST /api/analyze` | CSV text in the request body → JSON analysis |
| `POST /api/analyze/file` | Multipart CSV upload → JSON analysis |
| `POST /api/predict` | 784 grayscale pixels (28×28) → ONNX OK/NG probabilities |
| `GET /api/evaluate/sample?n=100` | Batch-evaluate the model on synthetic labeled samples: accuracy, NG recall, false-alarm rate, confusion matrix |
| `POST /api/evaluate` | Batch-evaluate on your own labeled sample set (`{samples:[{label,pixels}]}`) |
| `GET /api/samples/preset` | Eight preset sample images for the demo page (4 OK, 3 NG, 1 known missed NG); send any of them to `/api/predict` to see the judgment |

All analyze endpoints accept `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` for time-range NG Top-N queries. Records whose timestamp cannot be parsed are excluded when a range is given.

Docker:

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

## AI pipeline (train → export → infer)

`training/train_export_onnx.py` trains a small CNN in PyTorch on synthetic 28×28 defect images, exports ONNX (IR pinned to 8 for runtime compatibility), and verifies it with ONNX Runtime. The C# `/api/predict` endpoint loads the same file through ONNX Runtime. Training stays in Python; deployment needs no Python. `models/defect-cnn.onnx` is the trained export of that script (96.7% accuracy on the synthetic held-out set; 97.2% on 400 fresh synthetic samples via `/api/evaluate/sample`). For production use, retrain on labeled line data. The endpoint and evaluation logic stay the same.

**Next:** LLM-generated log summaries and defect reports on top of the analysis API.

## Layout

| Project | Responsibility |
|---|---|
| `VisionLogAnalyzer.Core` | Pure logic: CSV parsing, NG analysis (incl. time-range filtering), model-evaluation metrics, report formatting. No file or console I/O, directly unit-testable |
| `VisionLogAnalyzer.App` | Console entry point, composition only: reads config, registers DI, runs the report |
| `VisionLogAnalyzer.Api` | Minimal API: analysis endpoints (sample / text / file upload, time-range Top-N), ONNX inference, batch model evaluation, demo homepage, Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit tests, 18 cases locking down the analysis logic, time-range filtering, and evaluation metrics |
| `training/` | PyTorch training → ONNX export script (synthetic data; swap in real labeled images) |
| `models/` | Trained ONNX defect-classification model (synthetic-data export, 96.7% on the synthetic held-out set) |

## Running on your own logs

Requires the .NET 10 SDK. Point `VisionLog:InputPath` in `src/VisionLogAnalyzer.App/appsettings.json` at your file, or pass a path:

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV columns: `timestamp,station,result,defect`. The parser handles double-quoted fields (embedded commas do not split a field) and skips malformed rows instead of failing the whole report.

## Engineering concepts practiced

1. **Composition root**: `Program.cs` only registers services; every dependency arrives through constructors, so dependencies stay replaceable and logic stays testable.
2. **Options pattern**: the `VisionLog` section of `appsettings.json` binds to the strongly-typed `VisionLogOptions`, read via `IOptions<T>`.
3. **Testable pure logic**: `LogAnalyzer.Analyze` takes a record list and returns statistics with no side effects; a secondary sort key keeps output stable so assertions are not flaky.
4. **Payoff of layering**: exposing the API in M2 only added a time-range overload to Core. Console and API share one analysis implementation, locked down by one test suite. The evaluation metrics landed the same way, as pure Core logic behind two new endpoints.
5. **Training/deployment decoupling**: PyTorch trains, ONNX carries the model, C# infers. Deployment needs no Python. A failed model load degrades to 503 on the inference endpoints instead of taking the analysis endpoints down.

## Notes

A learning practice project. The sample logs and training images are synthetic; the model is trained on those images, and `/api/evaluate` checks it end to end. GitHub Actions builds and runs `dotnet test` on every push.

## License

[MIT](LICENSE)
