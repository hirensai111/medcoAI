from __future__ import annotations

import re
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any

from mcp import Client

from .mcp_connection import McpConnection, mcp_parameters  # noqa: F401  (mcp_parameters re-exported)
from .trace import Steps, provider_name
from .vision import AnalysisError, Reading, ToolRequest, VisionAgent

QUESTION_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
RECALL_MENTION =re.compile(r"\brecall(?:s|ed)?\b", re.I)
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


def prescription_request(reading: Reading) -> ToolRequest:
    """One batch request for every medicine line. Only drug details leave the reading."""
    items = [
        line.model_dump(include={"name", "strength", "dosage_form"}, exclude_none=True)
        for line in reading.prescription_items
    ]
    return ToolRequest(
        "lookup_prescription_labels", {"items": items},
        "Verify every medicine on the prescription against FDA labels in one batch call.",
    )


LOOKUP_KEYS = ("status", "found", "reason", "match_level", "matching_products", "note", "label", "candidates", "message")


def format_prescription_answer(reading: Reading, result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("results") or []
    items = []
    for index, line in enumerate(reading.prescription_items):
        row = rows[index] if index < len(rows) else None
        if row is None or (row.get("item") or {}).get("name") != line.name:
            # Results are paired by position; never attach one medicine's label to another.
            row = {"status": "error", "found": False,
                   "message": result.get("message") or "The batch lookup did not return this item."}
        lookup = {key: row[key] for key in LOOKUP_KEYS if row.get(key) is not None}
        items.append({**line.model_dump(exclude_none=True), "lookup": lookup})
    found = sum(1 for item in items if item["lookup"].get("found"))
    count = len(items)
    noun = "medicine" if count == 1 else "medicines"
    if result.get("status") == "error" and not found:
        message = f"I read {count} {noun} from the prescription, but the FDA label lookup could not be completed."
    else:
        message = f"I read {count} {noun} from the prescription and matched {found} of them to FDA labels."
    if reading.prescription_lines_omitted:
        message += (
            f" It lists {reading.prescription_lines_omitted} more, beyond the {count} I can check at once; "
            "ask about those separately."
        )
    return {
        "status": "prescription",
        "message": message,
        "prescription": {
            "items": items, "found_count": found, "batch_status": result.get("status"),
            "lines_omitted": reading.prescription_lines_omitted,
        },
    }


def wants_recall(question: str, inferred: bool = False) -> bool:
    return bool((inferred or RECALL_MENTION.search(question)) and not RECALL_OPT_OUT.search(question))


async def request_arguments(agent: VisionAgent, tool: ToolRequest) -> dict[str, Any]:
    arguments = await agent.request_tool(tool)
    if arguments != tool.arguments:
        raise AnalysisError("unverified_tool_call", "The tool request changed the photo-derived arguments.")
    return arguments


async def tool_result(client: Client, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Call an MCP tool. Returns the result and whether the connection itself failed."""
    try:
        reply = await client.call_tool(name, arguments)
        result = reply.structured_content if not reply.is_error else None
    except Exception:
        return {"status": "error", "message": "The MCP server stopped responding. It will restart on the next question."}, True
    if not result or "status" not in result:
        return {"status": "error", "message": "The MCP tool did not return a usable response."}, False
    return result, False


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


Event = tuple[str, dict[str, Any]]


def error_output(error: AnalysisError) -> dict[str, str]:
    return {"code": error.code, "message": str(error)}


async def open_mcp(connection: McpConnection, steps: Steps, holder: dict[str, Any]) -> AsyncIterator[Event]:
    """Reuse the open MCP session, or start the server over stdio if none is open."""
    label = "Use open MCP connection" if connection.is_open else "Connect to MCP server"
    call = steps.start("mcp", "connect", label, {"transport": "stdio", "command": connection.command})
    started = perf_counter()
    yield "step_start", call
    try:
        client, details = await connection.acquire()
    except Exception as error:
        yield "step_result", Steps.finish(call, started, "error", {"message": "The MCP server could not be started."})
        raise AnalysisError("mcp_unavailable", "The MCP tool server could not be reached.") from error
    holder["client"] = client
    yield "step_result", Steps.finish(call, started, "ok", details)


async def model_tool_request(
    agent: VisionAgent, tool: ToolRequest, steps: Steps, reason: str, holder: dict[str, Any],
) -> AsyncIterator[Event]:
    """Ask the model to request the tool, then check it kept the photo-derived arguments.

    A rejection is stored in ``holder["error"]`` after its trace step is emitted, and the
    caller raises it, so the step is always recorded before the turn ends.
    """
    call = steps.start("model", "request_tool", f"Model requests {tool.name}", {
        "reason": reason, "tool": tool.name, "arguments": tool.arguments,
    })
    started = perf_counter()
    yield "step_start", call
    try:
        arguments = await request_arguments(agent, tool)
    except AnalysisError as error:
        holder["error"] = error
        yield "step_result", Steps.finish(call, started, "rejected", error_output(error))
        return
    yield "step_result", Steps.finish(call, started, "ok", {
        "function_call": {"name": tool.name, "args": arguments},
        "check": "Arguments match the photo transcription.",
    })


async def mcp_tool_call(
    connection: McpConnection, name: str, arguments: dict[str, Any], steps: Steps, holder: dict[str, Any],
) -> AsyncIterator[Event]:
    call = {"id": steps.next_id(), "kind": "tool", "tool": name, "inputs": arguments}
    started = perf_counter()
    yield "tool_start", call
    result, connection_failed = await tool_result(holder["client"], name, arguments)
    if connection_failed:
        await connection.reset()
    holder["result"] = result
    yield "tool_result", {**call, "result": result, "elapsed_ms": round((perf_counter() - started) * 1000)}


async def analyze(
    agent: VisionAgent, image: bytes, mime_type: str, question: str, *, replay: bool,
    steps: Steps | None = None, mcp: McpConnection | None = None,
) -> AsyncIterator[Event]:
    """Run one photo question. Pass the app's shared ``mcp`` connection; without one,
    a temporary server is started and stopped for this call."""
    steps = steps or Steps(provider_name(agent, replay))
    # A live model occasionally returns an incomplete reading (for example a prescription with
    # no medicine lines). Read once more before giving up; replay readings are fixed, so skip it there.
    for attempt in range(1 if replay else 2):
        call = steps.start(
            "model", "read_photo",
            "Read the photo or document" if attempt == 0 else "Read again (first reading was incomplete)",
            {"image": {"mime_type": mime_type, "bytes": len(image)}, "question": question},
        )
        started = perf_counter()
        yield "step_start", call
        try:
            reading = await agent.read_image(image, mime_type, question)
        except AnalysisError as error:
            yield "step_result", Steps.finish(call, started, "error", error_output(error))
            raise
        reading = reading.model_copy(update={
            "recall_requested": wants_recall(question, reading.recall_requested),
            # A year printed on the document (e.g. its date) is not a request to filter recalls.
            "since_year": reading.since_year if QUESTION_YEAR.search(question) else None,
        })
        yield "step_result", Steps.finish(call, started, "ok", reading.model_dump(exclude_none=True))
        incomplete = reading.kind == "unreadable" or (reading.kind == "prescription" and not reading.prescription_items)
        if not incomplete:
            break
    yield "reading", {"data_mode": "replay" if replay else "live", **reading.model_dump(exclude_none=True)}
    prescription = reading.kind == "prescription"
    if not (reading.prescription_items if prescription else reading.kind == "medicine" and (reading.brand or reading.generic)):
        is_other = reading.kind == "non_medicine"
        skip = steps.start("agent", "skip_tools", "Skip tool calls", {"kind": reading.kind})
        yield "step_start", skip
        yield "step_result", Steps.finish(skip, perf_counter(), "skipped", {
            "reason": "The image is not a medicine package." if is_other
            else "No medicine lines could be read from the prescription." if prescription
            else "No brand or generic name could be read, so there is nothing to look up.",
        })
        yield "answer", {
            "status": "non_medicine" if is_other else "unreadable",
            "message": (
                "This image does not appear to show a medicine package or prescription."
                if is_other else "I couldn't read any medicines on this prescription. Please upload a clearer photo or PDF."
                if prescription else "I could not read enough to identify one medicine. Please upload a clearer package photo."
            ),
        }
        return

    label_result: dict[str, Any] = {}
    recall_result: dict[str, Any] | None = None
    next_tool = prescription_request(reading) if prescription else label_request(reading, generic=not bool(reading.brand))
    reason = (
        "Verify every medicine read from the prescription in one batch call." if prescription
        else "Verify the photographed package against the FDA label records."
    )
    own_connection = mcp is None
    connection = mcp or McpConnection(replay)
    holder: dict[str, Any] = {}
    try:
        async for event in open_mcp(connection, steps, holder):
            yield event
        if prescription:
            async for event in model_tool_request(agent, next_tool, steps, reason, holder):
                yield event
            if "error" in holder:
                raise holder["error"]
            async for event in mcp_tool_call(connection, next_tool.name, next_tool.arguments, steps, holder):
                yield event
            yield "answer", format_prescription_answer(reading, holder["result"])
            return
        for _ in range(3):
            async for event in model_tool_request(agent, next_tool, steps, reason, holder):
                yield event
            if "error" in holder:
                raise holder["error"]
            async for event in mcp_tool_call(connection, next_tool.name, next_tool.arguments, steps, holder):
                yield event
            result = holder["result"]
            if next_tool.name == "check_recalls":
                recall_result = result
                break

            label_result = result
            if result["status"] == "empty" and next_tool.arguments["search_by"] == "brand" and reading.generic:
                next_tool = label_request(reading, generic=True)
                reason = "The brand search found no OTC label, so retry once with the printed generic name."
            elif result.get("found") and reading.recall_requested:
                next_tool = recall_request(reading, result["label"])
                reason = "The label is verified and the question asks about recalls."
            else:
                break
    finally:
        if own_connection:
            await connection.close()

    yield "answer", format_answer(label_result, recall_result)
