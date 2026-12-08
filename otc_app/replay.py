from __future__ import annotations

import re
from typing import Any

from .vision import PrintedIngredient, Reading, ToolRequest

READINGS = {
    "confirmed-recall-lot": Reading(
        kind="medicine", brand="Systane Ultra PF", manufacturer="Alcon Laboratories",
        package_ndc="0065-1432-06", package_size="25 vials", lot="10101",
    ),
    "recall-lot-unreadable": Reading(
        kind="medicine", brand="Systane Ultra PF", manufacturer="Alcon Laboratories",
        package_ndc="0065-1432-06", package_size="25 vials",
    ),
    "generic-fallback": Reading(
        kind="medicine", brand="Allegra Allergy", generic="fexofenadine hydrochloride",
        manufacturer="Chattem, Inc.", strength="180 mg",
    ),
    "allegra-package": Reading(
        kind="medicine", brand="Allegra Allergy", generic="fexofenadine HCl",
        strength="180 mg", package_ndc="41167-4120-3", package_size="30 tablets",
    ),
    "wrong-strength": Reading(
        kind="medicine", brand="Dolo 650", generic="Paracetamol IP",
        manufacturer="Micro Labs Limited", strength="650 mg",
    ),
    "no-label-match": Reading(
        kind="medicine", brand="Saridon", generic="Propyphenazone, Paracetamol and Caffeine",
        ingredients=[
            PrintedIngredient(name="Propyphenazone", strength="150 mg"),
            PrintedIngredient(name="Paracetamol", strength="250 mg"),
            PrintedIngredient(name="Caffeine (anhydrous)", strength="50 mg"),
        ],
    ),
    "non-medicine": Reading(kind="non_medicine"),
    "unreadable": Reading(kind="unreadable"),
}


class ReplayVisionAgent:
    """Replays a selected transcription and explicit tool requests without a model."""

    def __init__(self, case: str):
        self.reading = READINGS[case]

    async def read_image(self, image: bytes, mime_type: str, question: str) -> Reading:
        return self.reading.model_copy(update={
            "recall_requested": bool(re.search(r"\brecall(?:s|ed)?\b", question, re.I)),
        })

    async def request_tool(self, tool: ToolRequest) -> dict[str, Any]:
        return tool.arguments
