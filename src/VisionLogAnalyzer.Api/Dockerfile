# Build from the repository root:
#   docker build -f src/VisionLogAnalyzer.Api/Dockerfile -t visionlog-api:latest .
#   docker run -p 8080:8080 visionlog-api:latest
#   curl http://localhost:8080/api/analyze/sample

FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src

COPY src/VisionLogAnalyzer.Core/ src/VisionLogAnalyzer.Core/
COPY src/VisionLogAnalyzer.Api/ src/VisionLogAnalyzer.Api/
# Api.csproj copies ../../models/defect-cnn.onnx to output at build time.
COPY models/ models/

RUN dotnet publish src/VisionLogAnalyzer.Api/VisionLogAnalyzer.Api.csproj -c Release -o /app/publish

FROM mcr.microsoft.com/dotnet/aspnet:10.0 AS runtime
WORKDIR /app

COPY --from=build /app/publish .
# Smoke model shipped in models/; replace with a real trained export, or mount
# your own at /app/models and set MODEL_PATH accordingly.
COPY models/ ./models/

ENV PORT=8080
ENV MODEL_PATH=/app/models/defect-cnn.onnx
EXPOSE 8080

ENTRYPOINT ["dotnet", "VisionLogAnalyzer.Api.dll"]
