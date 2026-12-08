from __future__ import annotations

import unittest

from otc_app.answers import answer_question, mentions_different_product


ALLEGRA_LABEL = {
    "brand": "Allegra Allergy",
    "generic": "fexofenadine hydrochloride",
    "dosage_form": "TABLET, FILM COATED",
    "active_ingredients": [{"name": "FEXOFENADINE HYDROCHLORIDE", "strength": "180 mg/1"}],
    "inactive_ingredients": ["Inactive ingredients colloidal silicon dioxide, croscarmellose sodium"],
    "uses": ["Uses temporarily relieves runny nose and sneezing due to hay fever"],
    "warnings": ["When using this product do not take with fruit juices"],
}
ALLEGRA = {"status": "identified", "label": ALLEGRA_LABEL}


class ChatAnswerTests(unittest.IsolatedAsyncioTestCase):
    async def test_ingredient_question_answers_directly(self):
        result = await answer_question("What is in this medicine?", ALLEGRA)
        self.assertEqual(
            result,
            "The active ingredient in Allegra Allergy is fexofenadine hydrochloride, 180 mg per tablet.",
        )

    async def test_uses_and_inactive_ingredients_use_separate_fields(self):
        uses = await answer_question("What is it used for?", ALLEGRA)
        inactive = await answer_question("What are the inactive ingredients?", ALLEGRA)
        self.assertIn("runny nose and sneezing", uses)
        self.assertIn("colloidal silicon dioxide", inactive)
        self.assertNotIn("inactive ingredients: Inactive ingredients", inactive)

    async def test_flattened_fda_uses_preserve_each_list_item(self):
        result = await answer_question("What is it used for?", {
            **ALLEGRA,
            "label": {**ALLEGRA_LABEL, "uses": [
                "Uses temporarily relieves these symptoms due to hay fever or other upper respiratory allergies: "
                "runny nose sneezing itchy, watery eyes itching of the nose or throat"
            ]},
        })
        self.assertEqual(result.splitlines(), [
            "The Allegra Allergy label says it temporarily relieves symptoms due to hay fever "
            "or other upper respiratory allergies.",
            "• Runny nose",
            "• Sneezing",
            "• Itchy, watery eyes",
            "• Itching of the nose or throat",
        ])

    async def test_sleepiness_is_qualified_when_the_warnings_do_not_address_it(self):
        result = await answer_question("Does it make you sleepy?", ALLEGRA)
        self.assertIn("Allegra Allergy don't mention drowsiness", result)
        self.assertNotIn("won't make you sleepy", result)

    async def test_manual_dosing_is_not_inferred_from_strength(self):
        result = await answer_question("How many should I take?", ALLEGRA)
        self.assertIn("A pharmacist or clinician", result)
        self.assertNotIn("180 mg", result)

    async def test_other_product_or_strength_cannot_inherit_the_current_label(self):
        self.assertFalse(mentions_different_product("What is in Allegra 180mg?", ALLEGRA_LABEL))
        self.assertTrue(mentions_different_product("What is in Allegra 60mg?", ALLEGRA_LABEL))
        self.assertTrue(mentions_different_product("Has Zyrtec been recalled?", ALLEGRA_LABEL))
        result = await answer_question("What is in Tylenol?", ALLEGRA)
        self.assertIn("Share the other medicine’s package", result)
        self.assertNotIn("fexofenadine hydrochloride", result)

    async def test_unverified_ingredient_answer_identifies_the_photo_as_the_source(self):
        result = await answer_question(
            "What is in this medicine?",
            {"status": "mismatch", "candidates": [ALLEGRA_LABEL]},
            reading={"generic": "Paracetamol IP", "strength": "650 mg"},
        )
        self.assertIn("The package appears to say Paracetamol IP, 650 mg", result)
        self.assertIn("couldn't verify", result)
        self.assertNotIn("fexofenadine", result.lower())

    async def test_recall_reply_preserves_scope_and_also_answers_identity(self):
        result = await answer_question("What is this medicine, and has it been recalled?", {
            **ALLEGRA,
            "recall_check": {"status": "empty", "coverage": {"from": "2004-01-01", "through": "2026-12-09"}},
        })
        self.assertIn("matches the U.S. OTC label for Allegra Allergy", result)
        self.assertIn("no matching recalls", result)
        self.assertIn("in the FDA records searched from 2004-01-01 through 2026-12-09", result)

    async def test_open_question_can_select_an_existing_label_excerpt(self):
        class Selector:
            async def select_label_evidence(self, question, brand, excerpts, history):
                self.excerpts = excerpts
                self.history = history
                return [0]

        selector = Selector()
        history = ({"role": "user", "content": "Can you explain the label?"},)
        result = await answer_question("Could you explain that detail?", ALLEGRA, history=history, agent=selector)
        self.assertIn("runny nose and sneezing", result)
        self.assertEqual(selector.history, history)
