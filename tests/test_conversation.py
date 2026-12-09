from __future__ import annotations

import base64
import json
import unittest

from otc_app.assistant import gemini_schema, parse_reply, ungrounded_arguments
from otc_app.chat import Conversation, chat_turn, record_tool_result
from otc_app.mcp_connection import McpConnection
from otc_app.replay import ReplayVisionAgent
from otc_app.vision import AnalysisError

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRfoAAAAASUVORK5CYII="
)


def text(reply):
    return [{"text": reply}]


def tool_call(tool, **args):
    return [{"functionCall": {"name": tool, "args": args}}]


class ScriptedModel(ReplayVisionAgent):
    """Replays the photo reading and answers chat turns from a script instead of Gemini."""

    converses = True
    model = "scripted"

    def __init__(self, case, script):
        super().__init__(case)
        self.script = list(script)
        self.payloads = []

    async def generate(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def turn_text(payload):
    """All text the model was sent in one request, for assertions."""
    return json.dumps(payload["contents"], ensure_ascii=False)


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mcp = McpConnection(replay=True)
        self.addAsyncCleanup(self.mcp.close)
        self.chat = Conversation(id="test")

    async def turn(self, model, question, *, photo=False, case=None):
        rows = []
        async for row in chat_turn(
            self.chat, question, agent=model, photo=(PNG, "image/png") if photo else None,
            replay=True, replay_case=case, mcp=self.mcp,
        ):
            rows.append(row)
        self.assertEqual(rows[-1][0], "answer")
        return rows

    async def test_followup_uses_history_and_verified_label_without_tools(self):
        model = ScriptedModel("allegra-package", [
            text("[[sources: label]] This is Allegra Allergy, an antihistamine with fexofenadine HCl 180 mg."),
            text("[[sources: label, general]] Allegra is a non-drowsy antihistamine for most people."),
        ])
        first = await self.turn(model, "What is this?", photo=True, case="allegra-package")
        self.assertEqual(first[-1][1]["answered_by"], "model")
        self.assertTrue(first[-1][1]["message"].startswith("This is Allegra Allergy"))

        second = await self.turn(model, "Does it make you drowsy?")
        answer = second[-1][1]
        self.assertEqual(answer["message"], "Allegra is a non-drowsy antihistamine for most people.")
        self.assertEqual(answer["sources"], ["label", "general"])
        self.assertEqual(answer["tools_used"], [])
        self.assertEqual(answer["label"]["brand"], "Allegra Allergy")
        self.assertNotIn("tool_start", [name for name, data in second])

        sent = model.payloads[-1]
        roles = [item["role"] for item in sent["contents"]]
        self.assertEqual(roles, ["user", "model", "user"])
        self.assertIn("What is this?", turn_text(sent))
        self.assertIn("This is Allegra Allergy", turn_text(sent))
        self.assertIn("verified_label", turn_text(sent))
        declared = [item["name"] for item in sent["tools"][0]["functionDeclarations"]]
        self.assertEqual(declared, ["lookup_drug_label", "check_recalls", "lookup_prescription_labels"])

    async def test_model_calls_the_recall_tool_when_context_lacks_it(self):
        model = ScriptedModel("confirmed-recall-lot", [
            text("[[sources: label, photo]] This is Systane Ultra PF lubricant eye drops."),
            tool_call(
                "check_recalls", name="Systane Ultra PF", lot="10101", package_ndc="0065-1432-06",
                manufacturer="Alcon Laboratories, Inc.", package_size="25 vials",
            ),
            text("[[sources: recall]] Yes. Your lot 10101 matches FDA recall D-0200-2025 for non-sterility."),
        ])
        await self.turn(model, "What is this medicine?", photo=True, case="confirmed-recall-lot")
        rows = await self.turn(model, "Has it been recalled?")

        steps = [
            (data["kind"], data.get("step") or data["tool"])
            for name, data in rows if name in {"step_result", "tool_result"}
        ]
        self.assertEqual(steps, [
            ("mcp", "connect"), ("model", "converse"), ("agent", "check_arguments"),
            ("tool", "check_recalls"), ("model", "converse"),
        ])
        self.assertIn('"functionResponse"', turn_text(model.payloads[-1]))
        self.assertIn("D-0200-2025", turn_text(model.payloads[-1]))
        answer = rows[-1][1]
        self.assertEqual(answer["tools_used"], ["check_recalls"])
        self.assertEqual(answer["recall_check"]["recalls"][0]["lot_match"], "match")
        self.assertEqual(self.chat.evidence["recall_check"]["status"], "found")

    async def test_invented_identifier_is_rejected_before_the_tool_runs(self):
        model = ScriptedModel("confirmed-recall-lot", [
            text("[[sources: label]] This is Systane Ultra PF."),
            tool_call("check_recalls", name="Systane Ultra PF", lot="99999"),
            text("[[sources: label]] I need the lot number printed on your box to check that."),
        ])
        await self.turn(model, "What is this medicine?", photo=True, case="confirmed-recall-lot")
        rows = await self.turn(model, "Has my box been recalled?")

        self.assertNotIn("tool_start", [name for name, data in rows])
        check = next(data for name, data in rows if name == "step_result" and data["step"] == "check_arguments")
        self.assertEqual(check["status"], "rejected")
        self.assertIn("lot", check["output"]["message"])
        self.assertIn('"rejected"', turn_text(model.payloads[-1]))
        self.assertIn("lot number", rows[-1][1]["message"])

    async def test_model_failure_falls_back_to_label_rules(self):
        model = ScriptedModel("allegra-package", [
            AnalysisError("vision_rate_limited", "Gemini rate-limited this request."),
        ])
        rows = await self.turn(model, "What is in this medicine?", photo=True, case="allegra-package")
        answer = rows[-1][1]
        self.assertEqual(answer["answered_by"], "rules")
        self.assertIn("fexofenadine", answer["message"].lower())
        failed = next(data for name, data in rows if name == "step_result" and data["step"] == "converse")
        self.assertEqual(failed["status"], "error")


class ConversationHelperTests(unittest.TestCase):
    def test_reply_sources_are_parsed_and_removed(self):
        self.assertEqual(
            parse_reply("[[sources: label, general]]\nIt can cause drowsiness."),
            ("It can cause drowsiness.", ["label", "general"]),
        )
        self.assertEqual(parse_reply("No tag here."), ("No tag here.", []))

    def test_arguments_must_come_from_the_conversation(self):
        allowed = "has systane ultra pf lot 10101 been recalled"
        self.assertEqual(ungrounded_arguments({"name": "Systane Ultra PF", "lot": "10101", "since_year": 2024}, allowed), [])
        self.assertEqual(ungrounded_arguments({"name": "Systane Ultra PF", "lot": "77777"}, allowed), ["lot"])
        self.assertEqual(ungrounded_arguments({"since_year": 1990}, allowed), ["since_year"])

    def test_mcp_schema_is_reduced_for_gemini(self):
        schema = {
            "type": "object", "title": "lookup",
            "properties": {
                "name": {"type": "string", "title": "Name"},
                "strength": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Strength"},
                "search_by": {"enum": ["brand", "generic"], "type": "string", "title": "Search By"},
            },
            "required": ["name", "search_by"],
        }
        self.assertEqual(gemini_schema(schema), {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "strength": {"type": "string"},
                "search_by": {"enum": ["brand", "generic"], "type": "string"},
            },
            "required": ["name", "search_by"],
        })

    def test_a_product_looked_up_by_name_is_kept_for_later_turns(self):
        chat = Conversation(id="lookup", evidence={"status": "identified", "label": {"brand": "Allegra Allergy"}})
        turn = {}
        record_tool_result(chat, "lookup_drug_label", {"name": "Zyrtec", "search_by": "brand"},
                           {"status": "found", "found": True, "label": {"brand": "Zyrtec"}}, turn)
        self.assertEqual(chat.lookups["Zyrtec"]["label"]["brand"], "Zyrtec")
        self.assertEqual(turn["label"]["brand"], "Zyrtec")
        self.assertEqual(chat.evidence["label"]["brand"], "Allegra Allergy")
