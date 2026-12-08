# OTC Medicine Assistant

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

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration check launches the server as a subprocess and calls both tools over stdio. Replay runs offline without an API key.
