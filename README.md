# VisionLogAnalyzer

[![.NET](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml/badge.svg)](https://github.com/PolarisNi/VisionLogAnalyzer/actions/workflows/dotnet.yml)

**English** | [简体中文](README.zh-CN.md)

**Industrial machine-vision inspection log analyzer (C# / .NET 10)** — console app, HTTP API, and an ONNX inference endpoint, all sharing one tested Core library. Reads inspection-log CSV files and reports total count, NG (defect) rate, per-station NG rates, and top defect reasons, with NG Top-N queries by time range.

I'm a machine-vision software engineer with 5 years of C#/.NET experience in new-energy battery manufacturing automation (50+ production lines shipped). This is my 0-to-1 engineering practice project: layered architecture (Core / App / Api / Tests), dependency injection, strongly-typed Options binding, and 14 xUnit tests — the parts a team framework usually provides, rebuilt by hand.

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

(The smoke model in `models/` is copied next to the binary at build time, so `/api/predict` works on a fresh clone with no setup. Set `MODEL_PATH` only to point at a different model file.)

Sample output (10 records): total 10, NG 5, NG rate 50.0%; per-station 60.0% / 50.0% / 33.3%; top defect: scratches (2).

To analyze your own log, set `VisionLog:InputPath` in `src/VisionLogAnalyzer.App/appsettings.json`, or pass a path:

```bash
dotnet run --project src/VisionLogAnalyzer.App -- D:\logs\real.csv
```

CSV columns: `timestamp,station,result,defect`. The parser handles quoted fields (commas inside quotes don't split), and malformed rows are skipped instead of failing the whole report.

## API endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Service and ONNX model status |
| `GET /api/analyze/sample` | Analyze the built-in 10-record sample (smoke test) |
| `POST /api/analyze` | CSV text in the request body → JSON analysis |
| `POST /api/analyze/file` | Multipart CSV upload → JSON analysis |
| `POST /api/predict` | 784 grayscale pixels (28×28) → ONNX OK/NG probabilities |

All analyze endpoints accept `?from=2026-10-30 08:00:00&to=2026-10-30 09:00:00&top=10` for time-range NG Top-N queries. Records whose timestamp cannot be parsed are excluded when a range is given.

Docker:

```bash
docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
docker run -p 8080:8080 visionlog-api:latest
```

## AI pipeline (train → export → infer)

`training/train_export_onnx.py` trains a small CNN in PyTorch on synthetic 28×28 defect images, exports ONNX (IR pinned to 8 for runtime compatibility), and verifies it with ONNX Runtime. The same file is loaded by the C# `/api/predict` endpoint via ONNX Runtime — training stays in Python, deployment needs no Python. `models/defect-cnn.onnx` is a tiny smoke model so the endpoint works out of the box; swap in a real export trained on labeled line data.

**Next:** LLM-generated log summaries and defect reports on top of the analysis API.

## Layout

| Project | Responsibility |
|---|---|
| `VisionLogAnalyzer.Core` | Pure logic: CSV parsing, NG analysis (incl. time-range filtering), report formatting. No file or console I/O, directly unit-testable |
| `VisionLogAnalyzer.App` | Console entry point; composition only — reads config, registers DI, runs the report |
| `VisionLogAnalyzer.Api` | Minimal API: analysis endpoints (sample / text / file upload, time-range Top-N) + ONNX inference endpoint, demo homepage, Dockerfile |
| `VisionLogAnalyzer.Tests` | xUnit tests, 14 cases locking down the analysis logic (incl. time-range filtering) |
| `training/` | PyTorch training → ONNX export script (synthetic data; swap in real labeled images) |
| `models/` | ONNX smoke model (trained on synthetic data, proves the pipeline end to end) |

## Engineering concepts practiced

1. **Composition Root**: `Program.cs` only registers services; every dependency arrives through constructors — replaceable dependencies, testable logic.
2. **Options pattern**: the `VisionLog` section of `appsettings.json` binds to a strongly-typed `VisionLogOptions`, read via `IOptions<T>`.
3. **Testable pure logic**: `LogAnalyzer.Analyze` takes a record list and returns statistics with no side effects; a secondary sort key keeps output stable so assertions never flake.
4. **The payoff of layering**: going API-first in M2 only added one time-range overload to Core — console and API share one analysis implementation, locked down by one test suite.
5. **Training/deployment decoupling**: PyTorch trains, ONNX exports, C# infers; the deployment side needs no Python, and a failed model load degrades to 503 instead of taking the analysis endpoints down.

## Notes

A learning project: sample data and the smoke model are synthetic. GitHub Actions builds and runs `dotnet test` on every push.

## License

[MIT](LICENSE)
