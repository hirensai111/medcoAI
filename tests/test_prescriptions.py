"""Prescription batches: read several medicines, verify them in one MCP call, answer about the set."""
from __future__ import annotations

import base64
import json
import sys
import unittest

import httpx
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import ValidationError

from otc_app.api import create_app, mime_type_for
from otc_app.assistant import gemini_schema, ungrounded_arguments
from otc_app.chat import Conversation, chat_turn
from otc_app.mcp_connection import McpConnection
from otc_app.replay import ReplayVisionAgent
from otc_app.vision import GeminiVisionAgent, Reading, schema_for
from otc_mcp.labels import capped, lookup_prescription_label, matches_prescribed_name, strength_filter
from otc_mcp.openfda import OpenFDA
from otc_mcp.replay import make_replay_transport

PDF = b"%PDF-1.4\n% synthetic test document\n"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRfoAAAAASUVORK5CYII="
)
SAMPLE_ITEMS = [
    {"name": "Lisinopril", "strength": "10 mg", "dosage_form": "tablet"},
    {"name": "Atorvastatin", "strength": "20 mg", "dosage_form": "tablet"},
    {"name": "Metformin HCl", "strength": "500 mg", "dosage_form": "tablet"},
]
# Words that would mean identifying details reached a schema, the trace, or the model.
IDENTITY_WORDS = ("patient", "prescriber", "birth", "address", "npi", "dea", "rx_number", "pharmacy")


def events(text):
    rows = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        rows.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return rows


class PrescriptionMatchingTests(unittest.IsolatedAsyncioTestCase):
    async def lookup(self, name, strength=None, form=None):
        async with httpx.AsyncClient(transport=make_replay_transport()) as client:
            return await lookup_prescription_label(OpenFDA(client), name, strength, form)

    async def test_each_sample_medicine_matches_a_single_ingredient_label(self):
        expected = {"Lisinopril": "0591-0407", "Atorvastatin": "0093-5059", "Metformin HCl": "0378-7185"}
        for item in SAMPLE_ITEMS:
            with self.subTest(item=item["name"]):
                result = await self.lookup(item["name"], item["strength"], item["dosage_form"])
                self.assertTrue(result["found"])
                self.assertEqual(result["match_level"], "ingredient_and_strength")
                label = result["label"]
                self.assertEqual(label["product_ndc"], expected[item["name"]])
                self.assertEqual(len(label["active_ingredients"]), 1)
                self.assertTrue(label["uses"])
                self.assertTrue(label["source_url"].startswith("https://dailymed.nlm.nih.gov/"))
                # Dosing stays out of scope, as for OTC labels.
                self.assertFalse({"directions", "dosage_and_administration"} & set(label))
                self.assertTrue(all(len(text) <= 905 for text in label.values() if isinstance(text, str)))

    async def test_boxed_warning_is_kept(self):
        result = await self.lookup("Lisinopril", "10 mg")
        self.assertIn("FETAL TOXICITY", result["label"]["boxed_warning"])

    async def test_wrong_strength_and_unknown_drug_are_not_matched(self):
        mismatch = await self.lookup("Lisinopril", "15 mg")
        self.assertEqual((mismatch["status"], mismatch["reason"]), ("mismatch", "strength_not_found"))
        self.assertFalse(mismatch["found"])
        unknown = await self.lookup("Zyvexa", "5 mg")
        self.assertEqual((unknown["status"], unknown["found"]), ("empty", False))

    def test_combination_products_do_not_match_a_single_drug(self):
        combination = {"product_type": "HUMAN PRESCRIPTION DRUG", "active_ingredients": [
            {"name": "LISINOPRIL", "strength": "10 mg/1"}, {"name": "HYDROCHLOROTHIAZIDE", "strength": "12.5 mg/1"},
        ]}
        single = {"active_ingredients": [{"name": "METFORMIN HYDROCHLORIDE", "strength": "500 mg/1"}]}
        brand = {"brand_name": "Lipitor", "active_ingredients": [{"name": "ATORVASTATIN CALCIUM TRIHYDRATE"}]}
        self.assertFalse(matches_prescribed_name("Lisinopril", combination))
        self.assertTrue(matches_prescribed_name("Lisinopril/HCTZ", combination))
        self.assertTrue(matches_prescribed_name("Metformin HCl", single))
        self.assertTrue(matches_prescribed_name("Lipitor", brand))

    def test_helpers(self):
        self.assertEqual(strength_filter("10 mg"), 'active_ingredients.strength:"10 mg/1"')
        self.assertIsNone(strength_filter("5 mg/5 mL"))
        long_text = "First sentence here. " * 80
        self.assertTrue(capped([long_text]).endswith("…"))
        self.assertLessEqual(len(capped([long_text])), 905)


class BatchToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_tool_over_stdio(self):
        params = StdioServerParameters(command=sys.executable, args=["-m", "otc_mcp.server", "--replay"])
        async with Client(params, read_timeout_seconds=20) as client:
            reply = await client.call_tool("lookup_prescription_labels", {"items": [
                *SAMPLE_ITEMS, {"name": "Lisinopril", "strength": "15 mg"}, {"name": "Zyvexa"},
            ]})
            result = reply.structured_content
            self.assertEqual((result["status"], result["found_count"]), ("partial", 3))
            self.assertEqual([row["item"]["name"] for row in result["results"]], [
                "Lisinopril", "Atorvastatin", "Metformin HCl", "Lisinopril", "Zyvexa",
            ])
            self.assertEqual([row["status"] for row in result["results"]], ["found", "found", "found", "mismatch", "empty"])

            too_many = await client.call_tool("lookup_prescription_labels", {"items": [{"name": "Lisinopril"}] * 9})
            self.assertEqual(too_many.structured_content["reason"], "batch_size")

            # The tool's input schema has no place for identifying details.
            tool = next(tool for tool in (await client.list_tools()).tools if tool.name == "lookup_prescription_labels")
            schema_text = json.dumps(tool.input_schema).lower()
            self.assertFalse([word for word in IDENTITY_WORDS if f'"{word}' in schema_text])


class PrescriptionChatTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = create_app("replay")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.addAsyncCleanup(self.app.state.mcp.close)
        self.addAsyncCleanup(self.client.aclose)

    async def send(self, question, *, document=None, conversation_id=None):
        data = {"question": question}
        files = None
        if document is not None:
            data["replay_case"] = "prescription-batch"
            files = {"image": document}
        if conversation_id:
            data["conversation_id"] = conversation_id
        response = await self.client.post("/chat", data=data, files=files)
        self.assertEqual(response.status_code, 200, response.text)
        rows = events(response.text)
        self.assertEqual(rows[-1][0], "answer", rows)
        return rows[0][1]["conversation_id"], rows

    async def test_prescription_pdf_is_verified_in_one_batch_and_answered(self):
        session, rows = await self.send("What are these medicines?", document=("prescription.pdf", PDF, "application/pdf"))
        steps = [
            (data["kind"], data.get("step") or data["tool"])
            for name, data in rows if name in {"step_result", "tool_result"}
        ]
        self.assertEqual(steps, [
            ("model", "read_photo"), ("mcp", "connect"), ("model", "request_tool"),
            ("tool", "lookup_prescription_labels"), ("agent", "compose_answer"),
        ])
        read = next(data for name, data in rows if name == "step_result" and data["step"] == "read_photo")
        self.assertEqual(read["inputs"]["image"]["mime_type"], "application/pdf")
        call = next(data for name, data in rows if name == "tool_start")
        self.assertEqual(call["inputs"], {"items": SAMPLE_ITEMS})

        answer = rows[-1][1]
        self.assertEqual(answer["status"], "prescription")
        items = answer["prescription"]["items"]
        self.assertEqual([item["lookup"]["status"] for item in items], ["found", "found", "found"])
        self.assertEqual(items[2]["directions"], "Take 1 tablet by mouth twice daily with meals")
        for name in ("Lisinopril", "Atorvastatin", "Metformin HCl"):
            self.assertIn(name, answer["message"])
        self.assertIn("3 matched FDA labels", answer["message"])

        # Nothing identifying travels through the stream: no such fields exist.
        stream_text = json.dumps([data for name, data in rows]).lower()
        self.assertFalse([word for word in ("patient_name", "prescriber", "date_of_birth", "rx_number") if word in stream_text])

        _, uses = await self.send("What is atorvastatin for?", conversation_id=session)
        self.assertIn("Atorvastatin", uses[-1][1]["message"])
        self.assertNotIn("Lisinopril", uses[-1][1]["message"])
        self.assertIn("reduce the risk", uses[-1][1]["message"].lower())

        _, together = await self.send("Can I take them together?", conversation_id=session)
        self.assertIn("drug-interaction", together[-1][1]["message"])
        self.assertIn("pharmacist", together[-1][1]["message"])

        _, directions = await self.send("How should I take the metformin?", conversation_id=session)
        self.assertIn("“Take 1 tablet by mouth twice daily with meals”", directions[-1][1]["message"])

        _, recall = await self.send("Have any of these been recalled?", conversation_id=session)
        self.assertIn("lot", recall[-1][1]["message"])
        self.assertNotIn("tool_start", [name for name, data in recall])

    async def test_sample_prescription_image_is_served_for_the_demo(self):
        response = await self.client.get("/demo-images/prescription-batch")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("prescription-batch", (await self.client.get("/health")).json()["replay_cases"])

    def test_pdf_uploads_are_recognised(self):
        self.assertEqual(mime_type_for(PDF), "application/pdf")
        self.assertEqual(mime_type_for(PNG), "image/png")


class PrescriptionPrivacyTests(unittest.IsolatedAsyncioTestCase):
    def test_identifying_fields_cannot_enter_a_reading(self):
        for payload in (
            {"kind": "prescription", "patient_name": "Sample Patient", "prescription_items": [{"name": "Lisinopril"}]},
            {"kind": "prescription", "prescription_items": [{"name": "Lisinopril", "prescriber": "Sample Prescriber"}]},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                Reading.model_validate(payload)

    async def test_gemini_is_asked_for_medicine_lines_only(self):
        sent = {}

        def respond(request):
            sent.update(json.loads(request.content))
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps({
                "kind": "prescription", "recall_requested": False,
                "prescription_items": [{"name": "Lisinopril", "strength": "10 mg", "directions": "Take 1 tablet daily"}],
            })}]}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            reading = await GeminiVisionAgent(client, "dummy-key").read_image(PDF, "application/pdf", "What is this?")
        self.assertEqual(reading.kind, "prescription")
        self.assertEqual(reading.prescription_items[0].name, "Lisinopril")
        self.assertEqual(sent["contents"][0]["parts"][0]["inlineData"]["mimeType"], "application/pdf")
        schema_text = json.dumps(sent["generationConfig"]["responseJsonSchema"]).lower()
        self.assertFalse([word for word in IDENTITY_WORDS if f'"{word}' in schema_text])
        instructions = " ".join(sent["systemInstruction"]["parts"][0]["text"].split())
        self.assertIn("Never transcribe the patient's name", instructions)


class IncompleteFirstRead(ReplayVisionAgent):
    """A live model whose first reading of a prescription comes back without medicine lines."""

    def __init__(self):
        super().__init__("prescription-batch")
        self.reads = 0

    async def read_image(self, image, mime_type, question):
        self.reads += 1
        return Reading(kind="prescription") if self.reads == 1 else self.reading


class ReadRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_incomplete_live_reading_is_read_again(self):
        from otc_app.workflow import analyze

        mcp = McpConnection(replay=True)
        self.addAsyncCleanup(mcp.close)
        agent = IncompleteFirstRead()
        rows = [row async for row in analyze(agent, PDF, "application/pdf", "What is this?", replay=False, mcp=mcp)]
        reads = [data for name, data in rows if name == "step_result" and data["step"] == "read_photo"]
        self.assertEqual(agent.reads, 2)
        self.assertEqual([read["label"] for read in reads], [
            "Read the photo or document", "Read again (first reading was incomplete)",
        ])
        self.assertEqual(rows[-1][1]["status"], "prescription")
        self.assertEqual(rows[-1][1]["prescription"]["found_count"], 3)


class ScriptedModel(ReplayVisionAgent):
    converses = True
    model = "scripted"

    def __init__(self, script):
        super().__init__("prescription-batch")
        self.script = list(script)
        self.payloads = []

    async def generate(self, payload):
        self.payloads.append(json.loads(json.dumps(payload)))
        return self.script.pop(0)


class PrescriptionConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mcp = McpConnection(replay=True)
        self.addAsyncCleanup(self.mcp.close)
        self.chat = Conversation(id="rx")

    async def turn(self, model, question, *, photo=False):
        rows = []
        async for row in chat_turn(
            self.chat, question, agent=model, photo=(PDF, "application/pdf") if photo else None,
            replay=True, replay_case="prescription-batch" if photo else None, mcp=self.mcp,
        ):
            rows.append(row)
        return rows

    async def test_model_answers_from_the_whole_prescription_and_batches_new_lookups(self):
        model = ScriptedModel([
            [{"text": "[[sources: label, photo]] Your prescription has three medicines: lisinopril, atorvastatin, and metformin."}],
            [{"functionCall": {"name": "lookup_prescription_labels", "args": {"items": [
                {"name": "Lisinopril", "strength": "10 mg"}, {"name": "Metformin HCl", "strength": "500 mg"},
            ]}}}],
            [{"text": "[[sources: label]] Both labels list interactions worth reviewing with your pharmacist."}],
            [{"functionCall": {"name": "lookup_prescription_labels", "args": {"items": [{"name": "Warfarin", "strength": "5 mg"}]}}}],
            [{"text": "[[sources: general]] Warfarin isn't on this prescription; which medicine did you mean?"}],
        ])
        first = await self.turn(model, "What is on this prescription?", photo=True)
        self.assertEqual(first[-1][1]["answered_by"], "model")
        context = json.dumps(model.payloads[0]["contents"][-1])
        self.assertIn("prescription", context)
        self.assertIn("Take 1 tablet by mouth at bedtime", context)

        second = await self.turn(model, "Recheck lisinopril and metformin for me")
        self.assertIn("lookup_prescription_labels", [data.get("tool") for name, data in second if name == "tool_start"])
        self.assertEqual(second[-1][1]["tools_used"], ["lookup_prescription_labels"])
        self.assertIn("Metformin HCl 500 mg", self.chat.lookups)

        third = await self.turn(model, "And what about my other one?")
        check = next(data for name, data in third if name == "step_result" and data["step"] == "check_arguments")
        self.assertEqual(check["status"], "rejected")
        self.assertIn("items[0].name", check["output"]["message"])
        self.assertNotIn("tool_start", [name for name, data in third])

    def test_nested_tool_schema_and_arguments(self):
        schema = {
            "type": "object",
            "$defs": {"Item": {"type": "object", "properties": {
                "name": {"type": "string", "description": "As written."},
                "strength": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            }, "required": ["name"]}},
            "properties": {"items": {"type": "array", "items": {"$ref": "#/$defs/Item"}}},
            "required": ["items"],
        }
        self.assertEqual(gemini_schema(schema), {"type": "object", "properties": {"items": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "As written."}, "strength": {"type": "string"}},
            "required": ["name"],
        }}}, "required": ["items"]})
        self.assertEqual(
            ungrounded_arguments({"items": [{"name": "Lisinopril"}, {"name": "Warfarin"}]}, "lisinopril 10 mg"),
            ["items[1].name"],
        )
        self.assertEqual(
            schema_for([{"name": "A", "strength": "1 mg"}, {"name": "B"}])["items"]["required"], ["name"],
        )


# ---------------------------------------------------------------- review fixes

def product(ndc, product_type, form, *ingredients, brand=None):
    names = " and ".join(name.title() for name, _ in ingredients)
    return {
        "product_ndc": ndc, "brand_name": brand or names, "generic_name": names, "labeler_name": "Example Labs",
        "product_type": product_type, "dosage_form": form,
        "active_ingredients": [{"name": name, "strength": strength} for name, strength in ingredients],
    }


def fake_fda(records, *, total=None):
    """openFDA stand-in: every NDC search returns `records`; every label search returns a stub label."""
    def respond(request):
        endpoint = request.url.path.rsplit("/", 1)[-1]
        if endpoint == "ndc.json":
            return httpx.Response(200, json={"meta": {"results": {"total": total or len(records)}}, "results": records})
        product_ndc = request.url.params["search"].split('"')[1]
        return httpx.Response(200, json={"meta": {"results": {"total": 1}}, "results": [
            {"set_id": f"set-{product_ndc}", "indications_and_usage": [f"Label for {product_ndc}."]},
        ]})
    return httpx.MockTransport(respond)


RX, OTC = "HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"


class MatchingFixTests(unittest.IsolatedAsyncioTestCase):
    async def lookup(self, records, name, strength=None, form=None, *, total=None):
        async with httpx.AsyncClient(transport=fake_fda(records, total=total)) as client:
            return await lookup_prescription_label(OpenFDA(client), name, strength, form)

    def test_every_identifying_word_must_match(self):
        lispro = {"active_ingredients": [{"name": "INSULIN LISPRO"}]}
        glargine = {"active_ingredients": [{"name": "INSULIN GLARGINE"}]}
        self.assertFalse(matches_prescribed_name("Insulin glargine", lispro))
        self.assertTrue(matches_prescribed_name("Insulin glargine", glargine))
        chloride = {"active_ingredients": [{"name": "POTASSIUM CHLORIDE"}]}
        self.assertFalse(matches_prescribed_name("Potassium citrate", chloride))
        carbonate = {"active_ingredients": [{"name": "CALCIUM CARBONATE"}]}
        self.assertFalse(matches_prescribed_name("Calcium acetate", carbonate))
        self.assertTrue(matches_prescribed_name("Calcium carbonate", carbonate))
        # Salt and hydrate words don't need to be written.
        statin = {"active_ingredients": [{"name": "ATORVASTATIN CALCIUM TRIHYDRATE"}]}
        self.assertTrue(matches_prescribed_name("Atorvastatin", statin))
        # A brand with the strength written inside the name.
        self.assertTrue(matches_prescribed_name("Lipitor 20 mg", {"brand_name": "Lipitor", "active_ingredients": []}))

    async def test_no_strength_is_reported_as_an_ingredient_only_match_and_prefers_rx(self):
        records = [
            product("0001-0001", OTC, "TABLET", ("IBUPROFEN", "200 mg/1")),
            product("0002-0002", RX, "TABLET", ("IBUPROFEN", "800 mg/1")),
        ]
        result = await self.lookup(records, "Ibuprofen")
        self.assertEqual(result["match_level"], "ingredient_only")
        self.assertIn("ingredient only", result["note"])
        self.assertEqual(result["label"]["product_ndc"], "0002-0002")

    async def test_extended_release_is_told_apart(self):
        records = [
            product("0001-0001", RX, "TABLET", ("METFORMIN HYDROCHLORIDE", "500 mg/1")),
            product("0002-0002", RX, "TABLET, EXTENDED RELEASE", ("METFORMIN HYDROCHLORIDE", "500 mg/1")),
        ]
        extended = await self.lookup(records, "Metformin ER", "500 mg", "tablet")
        immediate = await self.lookup(records, "Metformin", "500 mg", "tablet")
        self.assertEqual(extended["label"]["product_ndc"], "0002-0002")
        self.assertEqual(immediate["label"]["product_ndc"], "0001-0001")

    async def test_comma_strengths_and_too_many_records(self):
        records = [product("0001-0001", RX, "TABLET", ("METFORMIN HYDROCHLORIDE", "1000 mg/1"))]
        result = await self.lookup(records, "Metformin HCl", "1,000 mg")
        self.assertEqual(result["status"], "found")
        self.assertEqual(strength_filter("1,000 mg"), 'active_ingredients.strength:"1000 mg/1"')
        # The asked-for strength might be beyond the first 100 records: inconclusive, not "not found".
        beyond = await self.lookup(records, "Metformin HCl", "850 mg", total=760)
        self.assertEqual((beyond["status"], beyond["reason"]), ("ambiguous", "too_many_products"))


class BatchRobustnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_failing_item_does_not_sink_the_batch_and_rate_limits_retry(self):
        from unittest.mock import patch

        from otc_mcp.openfda import FDAError
        from otc_mcp.server import PrescribedItem, verify_batch

        calls = {"Busy": 0}

        async def fake_lookup(fda, name, strength=None, dosage_form=None):
            if name == "Broken":
                raise ValueError("malformed record")
            if name == "Busy":
                calls["Busy"] += 1
                if calls["Busy"] == 1:
                    raise FDAError("rate_limited", "openFDA rate-limited the request.")
            return {"status": "found", "found": True, "label": {"generic": name}}

        items = [PrescribedItem(name=name) for name in ("Lisinopril", "Broken", "Busy")]
        with patch("otc_mcp.server.lookup_prescription_label", fake_lookup), \
                patch("otc_mcp.server.RATE_LIMIT_PAUSE_SECONDS", 0), \
                self.assertLogs("otc_mcp.server", level="ERROR"):
            result = await verify_batch(None, items)
        self.assertEqual([row["status"] for row in result["results"]], ["found", "error", "found"])
        self.assertEqual(result["results"][1]["reason"], "lookup_failed")
        self.assertEqual(calls["Busy"], 2)
        self.assertEqual((result["status"], result["found_count"]), ("partial", 2))


class ReadingRobustnessTests(unittest.TestCase):
    def test_blank_long_and_extra_lines_do_not_break_the_reading(self):
        lines = [
            {"name": "   "},
            {"name": "Lisinopril", "directions": "Take daily per Dr. Jane Smith, filled 12/01/2026, ID 123456789. " + "x" * 300},
            *({"name": f"Drug {index}"} for index in range(9)),
        ]
        reading = Reading.model_validate({"kind": "prescription", "prescription_items": lines})
        self.assertEqual(len(reading.prescription_items), 8)
        self.assertEqual(reading.prescription_lines_omitted, 2)
        directions = reading.prescription_items[0].directions
        self.assertLessEqual(len(directions), 200)
        for identifier in ("Jane", "Smith", "12/01/2026", "123456789"):
            self.assertNotIn(identifier, directions)

    def test_results_are_never_attached_to_the_wrong_line(self):
        from otc_app.workflow import format_prescription_answer

        reading = Reading.model_validate({"kind": "prescription", "prescription_items": [
            {"name": "Lisinopril"}, {"name": "Atorvastatin"},
        ], "prescription_lines_omitted": 1})
        swapped = {"status": "found", "results": [
            {"item": {"name": "Atorvastatin"}, "status": "found", "found": True},
            {"item": {"name": "Lisinopril"}, "status": "found", "found": True},
        ]}
        answer = format_prescription_answer(reading, swapped)
        self.assertEqual([item["lookup"]["status"] for item in answer["prescription"]["items"]], ["error", "error"])
        self.assertIn("1 more", answer["message"])


class GroundingAndWordingTests(unittest.TestCase):
    def test_arguments_are_grounded_by_whole_words_and_identifiers_only(self):
        from otc_app.assistant import identifier_text

        self.assertEqual(ungrounded_arguments({"strength": "5 mg"}, "lisinopril 15 mg"), ["strength"])
        context = {"verified_label": {"brand": "Lisinopril", "drug_interactions": "Warfarin may interact."}}
        self.assertEqual(identifier_text(context), ["Lisinopril"])
        allowed = " | ".join(["what interacts with it?", *identifier_text(context)])
        self.assertEqual(ungrounded_arguments({"items": [{"name": "Warfarin"}]}, allowed), ["items[0].name"])

    def test_label_excerpts_skip_boilerplate(self):
        from otc_app.answers import label_sentence

        text = ("6 ADVERSE REACTIONS 6.1 Clinical Trials Experience Because clinical trials are conducted under widely "
                "varying conditions, adverse reaction rates cannot be directly compared. The most common adverse "
                "reactions are diarrhea and nausea. Other reactions occurred.")
        self.assertEqual(label_sentence(text), "The most common adverse reactions are diarrhea and nausea.")

    def test_items_are_matched_to_questions_by_whole_names(self):
        from otc_app.answers import is_mentioned

        vitamin_d = {"name": "Vitamin D3", "lookup": {}}
        self.assertFalse(is_mentioned(vitamin_d, {"is", "vitamin", "c", "safe"}))
        self.assertTrue(is_mentioned(vitamin_d, {"what", "is", "vitamin", "d3", "for"}))

    def test_summary_says_when_no_strength_was_matched(self):
        from otc_app.answers import prescription_answer

        prescription = {"items": [{"name": "Ibuprofen", "lookup": {
            "status": "found", "found": True, "match_level": "ingredient_only",
            "label": {"generic": "ibuprofen", "uses": "For pain."},
        }}]}
        self.assertIn("by strength where it was written", prescription_answer("What is this?", prescription))


class PrescriptionExtractionTests(unittest.IsolatedAsyncioTestCase):
    """A real failure: Gemini recognised a prescription but left out the optional medicine list."""

    async def test_a_prescription_without_lines_gets_a_dedicated_extraction_pass(self):
        payloads = []
        replies = [
            # First pass: classified correctly, but the optional list is missing.
            {"kind": "prescription", "recall_requested": False, "since_year": 2025},
            # Extraction pass: the list is the only, required field.
            {"prescription_items": [
                {"name": "Metformin", "strength": "500 mg", "dosage_form": "tablet",
                 "directions": "Take 1 tablet by mouth twice daily with meals."},
                {"name": "Neurobion Forte", "strength": "null", "dosage_form": "tablet", "patient": "John S. Miller"},
            ]},
        ]

        def respond(request):
            payloads.append(json.loads(request.content))
            text = json.dumps(replies[len(payloads) - 1])
            return httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            reading = await GeminiVisionAgent(client, "dummy-key").read_image(PNG, "image/png", "What's on this?")
        self.assertEqual(len(payloads), 2)
        schema = payloads[1]["generationConfig"]["responseJsonSchema"]
        self.assertEqual(schema["required"], ["prescription_items"])
        self.assertEqual(schema["properties"]["prescription_items"]["minItems"], 1)
        self.assertIn("Do not include lab tests", payloads[1]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual([line.name for line in reading.prescription_items], ["Metformin", "Neurobion Forte"])
        self.assertIsNone(reading.prescription_items[1].strength)  # "null" is not a strength
        self.assertNotIn("John", reading.model_dump_json())  # extra fields are dropped

    async def test_a_year_on_the_document_is_not_a_recall_filter(self):
        from otc_app.workflow import analyze

        class DatedReading(ReplayVisionAgent):
            async def read_image(self, image, mime_type, question):
                return self.reading.model_copy(update={"since_year": 2025})

        mcp = McpConnection(replay=True)
        self.addAsyncCleanup(mcp.close)
        for question, expected in (("What's on this?", None), ("Any recalls since 2025?", 2025)):
            with self.subTest(question=question):
                rows = [row async for row in analyze(DatedReading("prescription-batch"), PNG, "image/png", question, replay=True, mcp=mcp)]
                reading = next(data for name, data in rows if name == "reading")
                self.assertEqual(reading.get("since_year"), expected)
