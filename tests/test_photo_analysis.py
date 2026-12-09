from __future__ import annotations

import base64
import json
import os
import unittest
from unittest.mock import patch

import httpx

from otc_app.api import create_app
from otc_app.replay import ReplayVisionAgent
from otc_app.vision import AnalysisError, GeminiVisionAgent, ToolRequest
from otc_app.mcp_connection import McpConnection
from otc_app.trace import Steps
from otc_app.workflow import analyze, mcp_tool_call

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRfoAAAAASUVORK5CYII="
)
QUESTION = "What is this, and has it ever been recalled?"


STEP_EVENTS = {"step_start", "step_result"}


def events(response):
    result = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        result.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


def timeline(rows):
    """Finished trace steps in order: (kind, step or tool name, status)."""
    return [
        (data["kind"], data.get("step") or data["tool"], data.get("status") or data["result"]["status"])
        for name, data in rows if name in {"step_result", "tool_result"}
    ]


class AnalysisApiTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, case, question=QUESTION, *, steps=False):
        app = create_app("replay")
        self.addAsyncCleanup(app.state.mcp.close)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze", data={"question": question, "replay_case": case},
                files={"image": ("medicine.png", PNG, "image/png")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        rows = events(response)
        return rows if steps else [row for row in rows if row[0] not in STEP_EVENTS]

    async def test_trace_records_every_step_in_order(self):
        rows = await self.run_case("confirmed-recall-lot", steps=True)
        self.assertEqual(timeline(rows), [
            ("model", "read_photo", "ok"),
            ("mcp", "connect", "ok"),
            ("model", "request_tool", "ok"),
            ("tool", "lookup_drug_label", "found"),
            ("model", "request_tool", "ok"),
            ("tool", "check_recalls", "found"),
        ])
        finished = [data for name, data in rows if name in {"step_result", "tool_result"}]
        self.assertEqual([step["id"] for step in finished], list(range(1, len(finished) + 1)))
        self.assertTrue(all(isinstance(step["elapsed_ms"], int) for step in finished))
        connect = next(step for step in finished if step.get("step") == "connect")
        self.assertEqual(connect["output"]["tools"], ["lookup_drug_label", "check_recalls", "lookup_prescription_labels"])
        read = finished[0]
        self.assertEqual(read["provider"], "replay (recorded transcription)")
        self.assertEqual(read["inputs"]["image"], {"mime_type": "image/png", "bytes": len(PNG)})
        self.assertEqual(read["output"]["lot"], "10101")
        requests = [step for step in finished if step.get("step") == "request_tool"]
        self.assertIn("recalls", requests[1]["inputs"]["reason"])

    async def test_trace_explains_generic_retry_and_skipped_tools(self):
        rows = await self.run_case("generic-fallback", steps=True)
        reasons = [data["inputs"]["reason"] for name, data in rows if name == "step_start" and data["step"] == "request_tool"]
        self.assertIn("generic name", reasons[1])

        rows = await self.run_case("non-medicine", steps=True)
        self.assertEqual(timeline(rows), [("model", "read_photo", "ok"), ("agent", "skip_tools", "skipped")])

    async def test_trace_marks_a_rejected_model_tool_call(self):
        class ChangedArguments(ReplayVisionAgent):
            async def request_tool(self, tool):
                raise AnalysisError("unverified_tool_call", "The model's tool request changed a photo-derived argument.")

        rows = []
        with self.assertRaises(AnalysisError):
            async for row in analyze(ChangedArguments("allegra-package"), PNG, "image/png", QUESTION, replay=True):
                rows.append(row)
        self.assertEqual(timeline(rows)[-1], ("model", "request_tool", "rejected"))
        self.assertNotIn("tool_start", [name for name, data in rows])

    async def test_failed_mcp_call_resets_the_connection(self):
        class BrokenClient:
            async def call_tool(self, name, arguments):
                raise ConnectionError("server exited")

        class TrackedConnection:
            resets = 0

            async def reset(self):
                self.resets += 1

        connection = TrackedConnection()
        holder = {"client": BrokenClient()}
        rows = [row async for row in mcp_tool_call(connection, "lookup_drug_label", {"name": "Allegra"}, Steps("test"), holder)]
        self.assertEqual(connection.resets, 1)
        self.assertEqual(holder["result"]["status"], "error")
        self.assertIn("restart", rows[-1][1]["result"]["message"])

    async def test_connection_stops_its_server_on_close(self):
        connection = McpConnection(replay=True)
        client, details = await connection.acquire()
        self.assertEqual(details["connection"], "started")
        reply = await client.call_tool("lookup_drug_label", {"name": "Allegra Allergy", "search_by": "brand"})
        self.assertIn(reply.structured_content["status"], {"found", "empty", "mismatch", "ambiguous"})
        await connection.close()
        self.assertFalse(connection.is_open)

    async def test_verified_label_and_recall_stream(self):
        rows = await self.run_case("confirmed-recall-lot")
        self.assertEqual(
            [name for name, data in rows],
            ["reading", "tool_start", "tool_result", "tool_start", "tool_result", "answer"],
        )
        self.assertEqual(rows[0][1]["data_mode"], "replay")
        self.assertTrue(rows[0][1]["recall_requested"])
        self.assertEqual(rows[1][1]["tool"], "lookup_drug_label")
        self.assertEqual(rows[3][1]["tool"], "check_recalls")
        self.assertEqual(rows[-1][1]["recall_check"]["recalls"][0]["lot_match"], "match")

    async def test_explicit_recall_opt_out_keeps_lookup_label_only(self):
        rows = await self.run_case("allegra-package", "What is this medicine? Please do not check recalls.")
        self.assertFalse(rows[0][1]["recall_requested"])
        self.assertEqual(
            [data["tool"] for name, data in rows if name == "tool_start"], ["lookup_drug_label"]
        )
        self.assertIsNone(rows[-1][1]["recall_check"])

    async def test_brand_miss_falls_back_once(self):
        rows = await self.run_case("generic-fallback")
        starts = [data for name, data in rows if name == "tool_start"]
        self.assertEqual([row["tool"] for row in starts], [
            "lookup_drug_label", "lookup_drug_label", "check_recalls",
        ])
        self.assertEqual([row["inputs"]["search_by"] for row in starts[:2]], ["brand", "generic"])
        self.assertEqual(rows[-1][1]["status"], "identified")

    async def test_wrong_strength_blocks_recall(self):
        rows = await self.run_case("wrong-strength")
        self.assertEqual(
            [data["tool"] for name, data in rows if name == "tool_start"], ["lookup_drug_label"]
        )
        self.assertEqual(rows[-1][1]["status"], "mismatch")

    async def test_non_medicine_and_unreadable_skip_all_tools(self):
        for case in ("non-medicine", "unreadable"):
            with self.subTest(case=case):
                rows = await self.run_case(case)
                self.assertEqual([name for name, data in rows], ["reading", "answer"])

    async def test_invalid_file_type(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app("replay")), base_url="http://test"
        ) as client:
            response = await client.post(
                "/analyze", data={"question": QUESTION, "replay_case": "wrong-strength"},
                files={"image": ("bad.png", b"plain text", "image/png")},
            )
        self.assertEqual(response.status_code, 415)

    async def test_live_requires_explicit_credentials(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app("live")), base_url="http://test"
        ) as client:
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                response = await client.post(
                    "/analyze", data={"question": QUESTION},
                    files={"image": ("medicine.png", PNG, "image/png")},
                )
        self.assertEqual(response.status_code, 503)


def provider_response(part):
    return httpx.Response(200, json={
        "candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}],
    })


class GeminiContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_transcription_sends_an_image_and_reads_a_json_result(self):
        def respond(request):
            self.assertEqual(request.headers["x-goog-api-key"], "dummy-key")
            payload = json.loads(request.content)
            sent = payload["contents"][0]["parts"][0]["inlineData"]
            self.assertEqual(base64.b64decode(sent["data"]), PNG)
            self.assertEqual(sent["mimeType"], "image/png")
            self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
            return provider_response({"text": json.dumps({
                "kind": "medicine", "brand": "Dolo 650", "strength": "650 mg",
                "recall_requested": True,
            })})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await GeminiVisionAgent(client, "dummy-key").read_image(PNG, "image/png", QUESTION)
        self.assertEqual(result.strength, "650 mg")
        self.assertTrue(result.recall_requested)

    async def test_native_tool_call_is_checked_for_changed_photo_evidence(self):
        tool = ToolRequest("check_recalls", {"name": "Systane Ultra PF", "lot": "10101"}, "Find a recall.")

        for case in ("10101", "10102"):
            with self.subTest(lot=case):
                def respond(request):
                    payload = json.loads(request.content)
                    self.assertEqual(payload["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"], ["check_recalls"])
                    return provider_response({
                        "functionCall": {"name": "check_recalls", "args": {"name": "Systane Ultra PF", "lot": case}},
                    })

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    agent = GeminiVisionAgent(client, "dummy-key")
                    if case == "10101":
                        self.assertEqual(await agent.request_tool(tool), tool.arguments)
                    else:
                        with self.assertRaisesRegex(AnalysisError, "changed or omitted"):
                            await agent.request_tool(tool)
