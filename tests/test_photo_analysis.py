from __future__ import annotations

import base64
import json
import os
import unittest
from unittest.mock import patch

import httpx

from otc_app.api import create_app
from otc_app.vision import AnalysisError, GeminiVisionAgent, ToolRequest

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRfoAAAAASUVORK5CYII="
)
QUESTION = "What is this, and has it ever been recalled?"


def events(response):
    result = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        result.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


class AnalysisApiTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, case, question=QUESTION):
        transport = httpx.ASGITransport(app=create_app("replay"))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze", data={"question": question, "replay_case": case},
                files={"image": ("medicine.png", PNG, "image/png")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        return events(response)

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
