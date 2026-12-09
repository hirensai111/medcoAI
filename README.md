# MedCoAI

MedCoAI answers questions about medicines from a photo of a package or a prescription (photo or PDF). Gemini reads the image, a custom MCP server checks every fact against FDA records, and a live trace shows each model call, tool call, input, output, and timing.

- **Try it live:** [medcoai-production.up.railway.app](https://medcoai-production.up.railway.app/)
- **Architecture diagram:** [open in Excalidraw](https://excalidraw.com/#json=DOMXhbeXvaxRYX_OAXuIu,to1HyUpmfOrRdNBqx0cyTg)
- **AI and iteration log:** [PROCESS.md](PROCESS.md)

The MCP server exposes three tools over stdio:

- `lookup_drug_label` resolves the package in the FDA NDC Directory, checks its OTC classification and visible identifiers, then fetches the label. Only `found: true` confirms a match.
- `check_recalls` returns enforcement records with source links, the search date range, package evidence, and lot evidence. Pass the verified label identity and visible package details. A recall applies to the photographed package when both the package and affected lot match.
- `lookup_prescription_labels` verifies up to 8 medicines from a prescription in one batch call, matching each by ingredient and strength (see [Prescriptions](#prescriptions-batches)).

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

Open [MedCoAI](http://127.0.0.1:8000/) and ask a question with a medicine photo. Follow-up questions in the same chat reuse the verified label, so you can ask about ingredients, uses, warnings, or recalls without reattaching the photo. Expand the evidence under a reply for the label and sources. In replay mode, each example uses a bundled synthetic image and a recorded transcription. The [API console](http://127.0.0.1:8000/docs) is also available.

The chat posts `question` and, when present, `image` to `POST /chat`. Carry the `conversation_id` from the streamed `session` event into follow-up requests. The server keeps recent conversation context and verified evidence in memory. A new photo replaces the active medicine for future turns.

`GET /health` reports the active mode and available replay cases. Send a photo and question as multipart form fields to `POST /analyze`. The response streams `reading`, `tool_start`, `tool_result`, `step_start`, `step_result`, and `answer` events. Every step of a turn shares one ordered `id` sequence and carries its inputs, output or error, and `elapsed_ms`. MCP tool calls use the `tool_*` events. Model calls (reading the photo, requesting a tool), the MCP server connection, and app decisions (skipping tools, composing the answer) use the `step_*` events, with `kind` set to `model`, `mcp`, or `agent`. The workspace's live trace renders these events, grouped by question.

In live mode, Gemini holds the conversation ([otc_app/assistant.py](otc_app/assistant.py)). Each turn it receives the chat history, a context block with every FDA record gathered in the chat, and the MCP server's tools as function declarations built from the server's own input schemas. It answers from the gathered records when they cover the question, calls an MCP tool when FDA data could answer but has not been fetched (for example a recall check, a different lot or year, or another product named by the user), and otherwise answers from general knowledge. Each reply starts with a sources tag (label, recall, photo, general) that the UI shows as chips. The server runs a model-requested tool only if every name, NDC, and lot in its arguments appears in the user's messages or the gathered records. Dosing directions stay out of scope. Photo turns still verify the package through the fixed label and recall pipeline before the model writes the reply. Replay mode, and any turn where Gemini fails, falls back to the rule-based answers in [otc_app/answers.py](otc_app/answers.py).

The app starts the MCP server over stdio on the first question that needs a tool and keeps that session open for later questions, so only the first answer pays the server's startup time. If a tool call fails at the connection level, the session is dropped and the next question starts a fresh server. The trace's MCP step reports whether the connection was started, reused, or restarted. In replay mode, the selected case supplies a recorded transcription and seeded tool responses.

```powershell
curl.exe -N -F "image=@C:\path\to\package.jpg" -F "question=What is this and has it been recalled?" -F "replay_case=allegra-package" http://127.0.0.1:8000/analyze
```

For live vision, set `OTC_MODE=live` and `GEMINI_API_KEY` in the server environment before starting Uvicorn, and omit `replay_case` from the request. Set `GEMINI_MODEL` to override the default `gemini-3.1-flash-lite`. Live mode sends the uploaded photo and question to Gemini. Replay processes uploads locally and uses its predetermined transcription.

## Prescriptions (batches)

Upload a prescription as a photo or PDF and MedCoAI reads every medicine line (name, strength, form, directions, quantity as written; up to 8), then verifies them all in one call to the MCP tool `lookup_prescription_labels`. Each item is matched to U.S. prescription or OTC products by every identifying ingredient word and by strength when one is written, never as a combination product it doesn't name. One matching product's FDA label stands in for the item, with uses, boxed warning, contraindications, warnings, interactions, and common side effects capped to short excerpts. Dosing sections stay out of scope; the prescription's own directions are quoted as written. Follow-up questions can be about one medicine or all of them.

Privacy: the reading schema has no fields for the patient, prescriber, pharmacy, or Rx number, and rejects any it is sent; directions are also scrubbed of doctor names, dates, and long ID numbers. Only the medicine lines are kept, in memory, for the chat's 30-minute lifetime. In live mode the uploaded document itself goes to Gemini.

Replay mode includes a synthetic sample prescription (`otc_app/web/demo/sample-prescription.png`, marked as a test fixture) with recorded openFDA records for lisinopril, atorvastatin, and metformin.

## Architecture

[docs/architecture.excalidraw](docs/architecture.excalidraw) maps how the browser, the FastAPI server, the photo verification pipeline, the Gemini conversation loop, the shared MCP session, the MCP server, and openFDA connect. [Open the shared diagram in Excalidraw](https://excalidraw.com/#json=DOMXhbeXvaxRYX_OAXuIu,to1HyUpmfOrRdNBqx0cyTg), or load the file at [excalidraw.com](https://excalidraw.com) with File → Open.

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration check launches the server as a subprocess and calls both tools over stdio. Replay runs offline without an API key.
