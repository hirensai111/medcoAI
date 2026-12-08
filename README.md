# MedCoAI

The MCP server verifies U.S. over-the-counter product labels and searches FDA recall records. It exposes two tools over stdio.

- `lookup_drug_label` resolves the package in the FDA NDC Directory, checks its OTC classification and visible identifiers, then fetches the label. Only `found: true` confirms a match.
- `check_recalls` returns enforcement records with source links, the search date range, package evidence, and lot evidence. Pass the verified label identity and visible package details. A recall applies to the photographed package when both the package and affected lot match.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m otc_mcp.server --replay
```

Omit `--replay` for live openFDA requests. Set `OPENFDA_API_KEY` in the process environment if needed. The server uses the official MCP Python SDK v2, which calls the server class `MCPServer`.

Replay uses selected fields from published FDA records and scripted no-match responses. Each response includes `data_mode` so the client can show when replay is active. An unsupported replay query produces a `replay_miss` error.

## Run the MedCoAI workspace

```powershell
.\.venv\Scripts\python.exe -m uvicorn otc_app.api:app --host 127.0.0.1 --port 8000
```

Open [MedCoAI](http://127.0.0.1:8000/) and select an example to watch the analysis and MCP trace. In replay mode, each example uses a bundled synthetic image and a recorded transcription. In live mode, use Add photo or paste a package image. The [API console](http://127.0.0.1:8000/docs) is also available.

`GET /health` reports the active mode and available replay cases. Send a photo and question as multipart form fields to `POST /analyze`. The response streams `reading`, `tool_start`, `tool_result`, and `answer` events. In replay mode, the selected case supplies a recorded transcription and seeded tool responses.

```powershell
curl.exe -N -F "image=@C:\path\to\package.jpg" -F "question=What is this and has it been recalled?" -F "replay_case=allegra-package" http://127.0.0.1:8000/analyze
```

For live vision, set `OTC_MODE=live` and `GEMINI_API_KEY` in the server environment before starting Uvicorn, and omit `replay_case` from the request. Set `GEMINI_MODEL` to override the default `gemini-3.1-flash-lite`. Live mode sends the uploaded photo and question to Gemini. Replay processes uploads locally and uses its predetermined transcription.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration check launches the server as a subprocess and calls both tools over stdio. Replay runs offline without an API key.
