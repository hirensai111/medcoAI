from __future__ import annotations

import os
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from time import perf_counter
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from .vision import AnalysisError, Reading, ToolRequest, VisionAgent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECALL_MENTION = re.compile(r"\brecall(?:s|ed)?\b", re.I)
RECALL_OPT_OUT = re.compile(r"\b(?:do\s+not|don['’]t|skip|without)\b[^.!?]{0,45}\brecalls?\b", re.I)


def label_request(reading: Reading, *, generic: bool) -> ToolRequest:
    values = {
        "name": reading.generic if generic else reading.brand,
        "search_by": "generic" if generic else "brand",
        "strength": reading.strength,
        "manufacturer": reading.manufacturer,
        "package_ndc": reading.package_ndc,
        "observed_brand": reading.brand if generic else None,
    }
    return ToolRequest(
        "lookup_drug_label",
        {key: value for key, value in values.items() if value is not None},
        "Find a U.S. OTC label using the photographed medicine's visible identifiers.",
    )


def recall_request(reading: Reading, label: dict[str, Any]) -> ToolRequest:
    values = {
        "name": reading.brand or label["brand"],
        "package_ndc": label.get("package_ndc"),
        "manufacturer": label.get("manufacturer"),
        "package_size": reading.package_size,
        "lot": reading.lot,
        "since_year": reading.since_year,
    }
    return ToolRequest(
        "check_recalls",
        {key: value for key, value in values.items() if value is not None},
        "Search FDA enforcement records for the verified OTC product and visible lot.",
    )


def mcp_parameters(replay: bool) -> StdioServerParameters:
    command = ["-m", "otc_mcp.server"]
    if replay:
        command.append("--replay")
    api_key = None if replay else os.getenv("OPENFDA_API_KEY")
    return StdioServerParameters(
        command=sys.executable, args=command, cwd=str(PROJECT_ROOT),
        env={"OPENFDA_API_KEY": api_key} if api_key else None,
    )


def wants_recall(question: str, inferred: bool = False) -> bool:
    return bool((inferred or RECALL_MENTION.search(question)) and not RECALL_OPT_OUT.search(question))


async def request_arguments(agent: VisionAgent, tool: ToolRequest) -> dict[str, Any]:
    arguments = await agent.request_tool(tool)
    if arguments != tool.arguments:
        raise AnalysisError("unverified_tool_call", "The tool request changed the photo-derived arguments.")
    return arguments


async def tool_result(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        reply = await client.call_tool(name, arguments)
        result = reply.structured_content if not reply.is_error else None
    except Exception:
        result = None
    if not result or "status" not in result:
        return {"status": "error", "message": "The MCP tool did not return a usable response."}
    return result


def format_answer(
    label_result: dict[str, Any], recall_result: dict[str, Any] | None
) -> dict[str, Any]:
    if not label_result.get("found"):
        reason = label_result["status"]
        messages = {
            "empty": "No matching U.S. OTC label was found in the records searched.",
            "mismatch": "The candidate label differs from the visible package. The medicine remains unverified.",
            "ambiguous": "The label lookup was inconclusive. A clear photo of the package code and strength may help.",
            "outside_scope": "The available records did not establish a U.S. OTC match.",
            "error": "The label lookup could not be completed.",
        }
        return {
            "status": reason,
            "message": messages.get(reason, "The label could not be verified."),
            "candidates": label_result.get("candidates", []),
        }

    label = label_result["label"]
    message = f"Verified U.S. OTC label for {label['brand']}."
    if recall_result:
        records = recall_result.get("recalls", [])
        matched = [record for record in records if record["package_match"] and record["lot_match"] == "match"]
        if matched:
            ids = ", ".join(record["recall_number"] for record in matched if record.get("recall_number"))
            message += f" The package and lot match FDA recall {ids}." if ids else " The package and lot match an FDA recall record."
        elif recall_result["status"] == "empty":
            message += " No matching recalls were found in the FDA records searched."
        elif recall_result["status"] == "error":
            message += " The recall lookup could not be completed."
        else:
            message += " The search returned recall records. Whether they apply to this package and lot remains unverified."
    return {"status": "identified", "message": message, "label": label, "recall_check": recall_result}


async def analyze(
    agent: VisionAgent, image: bytes, mime_type: str, question: str, *, replay: bool,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    reading = await agent.read_image(image, mime_type, question)
    reading = reading.model_copy(update={"recall_requested": wants_recall(question, reading.recall_requested)})
    yield "reading", {"data_mode": "replay" if replay else "live", **reading.model_dump(exclude_none=True)}
    if reading.kind != "medicine" or not (reading.brand or reading.generic):
        is_other = reading.kind == "non_medicine"
        yield "answer", {
            "status": "non_medicine" if is_other else "unreadable",
            "message": (
                "This image does not appear to show a medicine package."
                if is_other else "I could not read enough to identify one medicine. Please upload a clearer package photo."
            ),
        }
        return

    label_result: dict[str, Any] = {}
    recall_result: dict[str, Any] | None = None
    next_tool = label_request(reading, generic=not bool(reading.brand))
    async with Client(mcp_parameters(replay), read_timeout_seconds=25) as client:
        for step in range(1, 4):
            arguments = await request_arguments(agent, next_tool)
            call = {"id": step, "tool": next_tool.name, "inputs": arguments}
            start = perf_counter()
            yield "tool_start", call
            result = await tool_result(client, next_tool.name, arguments)
            yield "tool_result", {**call, "result": result, "elapsed_ms": round((perf_counter() - start) * 1000)}
            if next_tool.name == "check_recalls":
                recall_result = result
                break

            label_result = result
            if result["status"] == "empty" and arguments["search_by"] == "brand" and reading.generic:
                next_tool = label_request(reading, generic=True)
            elif result.get("found") and reading.recall_requested:
                next_tool = recall_request(reading, result["label"])
            else:
                break

    yield "answer", format_answer(label_result, recall_result)
