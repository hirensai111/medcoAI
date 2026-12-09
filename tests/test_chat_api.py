from __future__ import annotations

import base64
import json
import unittest

import httpx

from otc_app.api import create_app
from otc_app.chat import CHAT_TTL_SECONDS, ChatBusy, ChatStore

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRfoAAAAASUVORK5CYII="
)


def without_steps(rows):
    """Event names other than model/agent trace steps, to check which tools ran."""
    return [name for name, data in rows if name not in {"step_start", "step_result"}]


def finished_steps(rows):
    return [data for name, data in rows if name in {"step_result", "tool_result"}]


class ChatApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = create_app("replay")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.addAsyncCleanup(self.app.state.mcp.close)
        self.addAsyncCleanup(self.client.aclose)

    async def send(self, question, *, case=None, conversation_id=None):
        fields = {"question": question}
        if case is not None:
            fields["replay_case"] = case
        if conversation_id is not None:
            fields["conversation_id"] = conversation_id
        response = await self.client.post(
            "/chat", data=fields,
            files={"image": ("medicine.png", PNG, "image/png")} if case else None,
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = []
        for block in response.text.strip().split("\n\n"):
            name, data = block.split("\n", 1)
            events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
        self.assertEqual(events[0][0], "session")
        self.assertEqual(events[-1][0], "answer", events)
        return events[0][1]["conversation_id"], events

    async def test_ingredient_question_and_followup_reuse_verified_package(self):
        session, first = await self.send("What is in this medicine?", case="allegra-package")
        answer = first[-1][1]
        self.assertEqual(answer["status"], "identified")
        self.assertIn("fexofenadine", answer["message"].lower())
        self.assertFalse(answer["message"].startswith("Verified U.S. OTC label"))

        next_session, second = await self.send("How strong is it?", conversation_id=session)
        self.assertEqual(session, next_session)
        self.assertEqual(without_steps(second), ["session", "answer"])
        self.assertIn("180", second[-1][1]["message"])
        self.assertEqual(second[-1][1]["label"]["brand"], "Allegra Allergy")

        _, switched = await self.send("Has Benadryl been recalled?", conversation_id=session)
        self.assertEqual(without_steps(switched), ["session", "answer"])
        self.assertEqual(switched[-1][1]["status"], "needs_photo")
        self.assertNotIn("label", switched[-1][1])
        _, followup = await self.send("What is in it?", conversation_id=session)
        self.assertEqual(followup[-1][1]["status"], "needs_photo")
        self.assertNotIn("Allegra", followup[-1][1]["message"])

    async def test_recall_followup_searches_for_prior_verified_product(self):
        session, first = await self.send("What is this medicine?", case="confirmed-recall-lot")
        self.assertIsNone(first[-1][1]["recall_check"])

        _, second = await self.send("Has it ever been recalled?", conversation_id=session)
        calls = [data for name, data in second if name == "tool_start"]
        self.assertEqual([call["tool"] for call in calls], ["check_recalls"])
        self.assertEqual(calls[0]["inputs"]["lot"], "10101")
        answer = second[-1][1]
        self.assertIn("D-0200-2025", answer["message"])
        self.assertEqual(answer["recall_check"]["recalls"][0]["lot_match"], "match")

        _, cached = await self.send("Why was it recalled?", conversation_id=session)
        self.assertEqual(without_steps(cached), ["session", "answer"])

        _, filtered = await self.send("What about since 2025?", conversation_id=session)
        calls = [data for name, data in filtered if name == "tool_start"]
        self.assertEqual([call["inputs"]["since_year"] for call in calls], [2025])
        self.assertEqual(filtered[-1][1]["recall_check"]["coverage"]["from"], "2025-01-01")
        self.assertEqual(filtered[-1][1]["recall_check"]["status"], "empty")

    async def test_new_photo_cannot_reuse_prior_product_label(self):
        session, _ = await self.send("What is in this medicine?", case="allegra-package")
        replaced_session, replacement = await self.send(
            "What is in this medicine?", case="wrong-strength", conversation_id=session
        )
        self.assertEqual(replaced_session, session)
        self.assertEqual(replacement[-1][1]["status"], "mismatch")
        _, followup = await self.send("Has it been recalled?", conversation_id=session)
        self.assertEqual(without_steps(followup), ["session", "answer"])
        self.assertEqual(followup[-1][1]["status"], "mismatch")
        self.assertNotIn("label", followup[-1][1])
        self.assertNotIn("Allegra", followup[-1][1]["message"])

    async def test_trace_covers_photo_turn_followup_tools_and_answer(self):
        session, first = await self.send("What is this medicine?", case="confirmed-recall-lot")
        steps = finished_steps(first)
        self.assertEqual(
            [step.get("step") or step["tool"] for step in steps],
            ["read_photo", "connect", "request_tool", "lookup_drug_label", "compose_answer"],
        )
        self.assertEqual([step["id"] for step in steps], [1, 2, 3, 4, 5])
        self.assertIn("without a model call", steps[-1]["output"]["method"])
        self.assertEqual(steps[-1]["inputs"]["evidence"]["verified_label"], "Systane ULTRA")

        _, second = await self.send("Has it ever been recalled?", conversation_id=session)
        steps = finished_steps(second)
        self.assertEqual(
            [(step["kind"], step.get("step") or step["tool"]) for step in steps],
            [("mcp", "connect"), ("model", "request_tool"), ("tool", "check_recalls"), ("agent", "compose_answer")],
        )
        self.assertEqual(steps[-1]["inputs"]["evidence"]["recall_check"], "found")

        _, cached = await self.send("Why was it recalled?", conversation_id=session)
        self.assertEqual([step["step"] for step in finished_steps(cached)], ["compose_answer"])

    async def test_mcp_server_starts_once_and_is_reused(self):
        session, first = await self.send("What is this medicine?", case="confirmed-recall-lot")
        _, second = await self.send("Has it ever been recalled?", conversation_id=session)
        _, other = await self.send("What is in this medicine?", case="allegra-package")

        connects = [
            next(data for name, data in rows if name == "step_result" and data["step"] == "connect")
            for rows in (first, second, other)
        ]
        self.assertEqual([step["label"] for step in connects], [
            "Connect to MCP server", "Use open MCP connection", "Use open MCP connection",
        ])
        self.assertEqual([step["output"]["connection"] for step in connects], ["started", "reused", "reused"])
        self.assertEqual([step["output"]["server_starts"] for step in connects], [1, 1, 1])
        self.assertEqual([step["output"]["questions_on_connection"] for step in connects], [1, 2, 3])
        self.assertEqual(connects[1]["output"]["tools"], ["lookup_drug_label", "check_recalls", "lookup_prescription_labels"])

        await self.app.state.mcp.reset()
        _, after_reset = await self.send("What is in this medicine?", case="allegra-package")
        restart = next(data for name, data in after_reset if name == "step_result" and data["step"] == "connect")
        self.assertEqual(restart["output"]["connection"], "restarted")
        self.assertEqual(restart["output"]["server_starts"], 2)
        self.assertEqual(after_reset[-1][1]["status"], "identified")

    async def test_missing_session_requests_photo(self):
        provided_id = "no-stored-session"
        actual, rows = await self.send("What was it used for?", conversation_id=provided_id)
        self.assertNotEqual(provided_id, actual)
        self.assertTrue(rows[0][1]["context_expired"])
        self.assertEqual(rows[-1][1]["status"], "needs_photo")
        self.assertIn("photo", rows[-1][1]["message"])


class ConversationStoreTests(unittest.TestCase):
    def test_concurrent_turn_is_rejected_and_expired_session_is_replaced(self):
        chats = ChatStore()
        original, _ = chats.acquire(None)
        with self.assertRaises(ChatBusy):
            chats.acquire(original.id)
        chats.release(original)
        original.last_active -= CHAT_TTL_SECONDS + 1
        replacement, expired = chats.acquire(original.id)
        self.assertTrue(expired)
        self.assertNotEqual(original.id, replacement.id)
        self.assertNotIn(original.id, chats.chats)
