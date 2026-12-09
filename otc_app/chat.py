from __future__ import annotations

import re
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from secrets import token_urlsafe
from time import monotonic, perf_counter
from typing import Any

from .answers import answer_question, mentions_different_product
from .assistant import converse, normalize
from .mcp_connection import McpConnection
from .trace import Steps, provider_name
from .vision import AnalysisError, Reading, VisionAgent
from .workflow import (
    analyze,
    error_output,
    format_answer,
    mcp_tool_call,
    model_tool_request,
    open_mcp,
    recall_request,
    wants_recall,
)

CHAT_TTL_SECONDS = 30 * 60
# Products looked up by name that stay in the model's context; fits a full prescription batch.
MAX_LOOKUPS = 8
MAX_CHATS = 64
RECALL_SINCE = re.compile(r"\b(?:since|from)\s+((?:19|20)[0-9]{2})\b", re.I)
RECALL_SCOPE_FOLLOWUP = re.compile(r"(?:what about |and |only )?(?:since|from) (?:19|20)[0-9]{2}[?.! ]*", re.I)
RECALL_REFRESH = re.compile(r"\b(?:again|recheck|latest|current|today|ever)\b", re.I)


class ChatBusy(Exception):
    pass


class ChatStoreFull(Exception):
    pass


@dataclass
class Conversation:
    id: str
    last_active: float = field(default_factory=monotonic)
    busy: bool = False
    replay_case: str | None = None
    reading: dict[str, Any] | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    history: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=12))
    recall_since: int | None = None
    # Products the model looked up by name in this chat, keyed by the name asked for.
    lookups: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Verified products from earlier photos, so the model can compare them.
    previous_labels: list[dict[str, Any]] = field(default_factory=list)

    def start_package(self, replay_case: str | None, *, keep_history: bool = False) -> None:
        label = self.evidence.get("label")
        if keep_history and label:
            brief = {key: label.get(key) for key in ("brand", "generic", "manufacturer", "active_ingredients", "purpose")}
            self.previous_labels = [brief, *self.previous_labels][:2]
        elif not keep_history:
            self.previous_labels = []
            self.lookups = {}
            self.history.clear()
        self.replay_case = replay_case
        self.reading = None
        self.evidence = {}
        self.recall_since = None


class ChatStore:
    """Short-lived conversation evidence for one local application process."""

    def __init__(self) -> None:
        self.chats: OrderedDict[str, Conversation] = OrderedDict()

    def acquire(self, requested_id: str | None) -> tuple[Conversation, bool]:
        now = monotonic()
        for chat_id, chat in tuple(self.chats.items()):
            if now - chat.last_active > CHAT_TTL_SECONDS:
                del self.chats[chat_id]
        chat = self.chats.get(requested_id) if requested_id else None
        context_expired = requested_id is not None and chat is None
        if chat is None:
            if len(self.chats) >= MAX_CHATS:
                oldest = next((c.id for c in self.chats.values() if not c.busy), None)
                if oldest is None:
                    raise ChatStoreFull
                del self.chats[oldest]
            chat = Conversation(id=token_urlsafe(32))
            self.chats[chat.id] = chat
        elif chat.busy:
            raise ChatBusy
        chat.busy = True
        chat.last_active = now
        self.chats.move_to_end(chat.id)
        return chat, context_expired

    @staticmethod
    def release(chat: Conversation) -> None:
        chat.busy = False
        chat.last_active = monotonic()


class SelectionRecorder:
    """Passes label-excerpt selection through to the model and records each call for the trace."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        if name != "select_label_evidence" or not hasattr(self._agent, name):
            raise AttributeError(name)

        async def select(question: str, brand: str, excerpts: Any, history: Any) -> list[int]:
            started = perf_counter()
            try:
                picked = await self._agent.select_label_evidence(question, brand, excerpts, history)
            except AnalysisError as error:
                self.calls.append({"status": "error", **error_output(error), "elapsed_ms": elapsed_since(started)})
                raise
            self.calls.append({
                "status": "ok", "selected_excerpts": [excerpts[index] for index in picked],
                "elapsed_ms": elapsed_since(started),
            })
            return picked

        return select


def elapsed_since(started: float) -> int:
    return round((perf_counter() - started) * 1000)


def evidence_summary(evidence: dict[str, Any]) -> dict[str, Any]:
    label = evidence.get("label") or {}
    recall = evidence.get("recall_check") or {}
    return {
        "label_status": evidence.get("status", "none"),
        "verified_label": label.get("brand"),
        "recall_check": recall.get("status"),
    }


def chat_context(chat: Conversation) -> dict[str, Any]:
    """Everything verified so far in this chat, as the model's CONTEXT block."""
    context: dict[str, Any] = {}
    evidence = chat.evidence
    if chat.reading:
        context["photo_transcription"] = {
            key: value for key, value in chat.reading.items()
            if key not in {"data_mode", "recall_requested", "since_year", "prescription_items"}
        }
    if evidence.get("prescription"):
        # Each line as written, with its FDA label lookup. No patient details exist to include.
        context["prescription"] = evidence["prescription"]
    if evidence:
        context["photo_lookup"] = {"status": evidence.get("status"), "summary": evidence.get("message")}
        if evidence.get("label"):
            context["verified_label"] = evidence["label"]
        if evidence.get("candidates"):
            context["candidate_labels"] = evidence["candidates"]
        if evidence.get("recall_check"):
            context["recall_search"] = evidence["recall_check"]
    if chat.lookups:
        context["name_lookups"] = chat.lookups
    if chat.previous_labels:
        context["earlier_products_in_chat"] = chat.previous_labels
    if not context:
        context["note"] = "No medicine photo has been shared in this chat yet."
    return context


def record_tool_result(
    chat: Conversation, name: str, arguments: dict[str, Any], result: dict[str, Any], turn: dict[str, Any],
) -> None:
    """Keep what a model-requested tool returned, so later turns can use it."""
    primary = chat.evidence.get("label") or {}
    primary_names = {normalize(value) for value in (primary.get("brand"), (chat.reading or {}).get("brand")) if value}
    asked = arguments.get("name") or ""
    if name == "lookup_prescription_labels":
        for row in result.get("results") or []:
            item = row.get("item") or {}
            if item.get("name"):
                # Key by name and strength, so two strengths of one drug don't overwrite each other.
                key = " ".join(filter(None, (item["name"], item.get("strength"))))
                chat.lookups[key] = {name: row.get(name) for name in ("status", "match_level", "label", "candidates") if row.get(name)}
    elif name == "lookup_drug_label":
        if result.get("found"):
            label = result["label"]
            if normalize(label.get("brand") or "") in primary_names:
                return
            chat.lookups[asked] = {"status": "found", "label": label}
            turn["label"] = label
        else:
            chat.lookups[asked] = {
                "status": result.get("status"), "reason": result.get("reason"),
                "candidates": (result.get("candidates") or [])[:3],
            }
    elif name == "check_recalls":
        if primary and normalize(asked) in primary_names:
            chat.evidence = format_answer({"found": True, "label": primary}, result)
            chat.recall_since = arguments.get("since_year")
            turn["primary_recall"] = True
        else:
            chat.lookups.setdefault(asked, {})["recall_check"] = result
            if turn.get("label") and normalize(turn["label"].get("brand") or "") == normalize(asked):
                turn["recall_check"] = result
    # Keep only the most recent few lookups in the model's context.
    while len(chat.lookups) > MAX_LOOKUPS:
        chat.lookups.pop(next(iter(chat.lookups)))


async def chat_turn(
    chat: Conversation, question: str, *, agent: VisionAgent | None,
    photo: tuple[bytes, str] | None, replay: bool, replay_case: str | None, mcp: McpConnection,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    steps = Steps(provider_name(agent, replay))
    conversational = bool(getattr(agent, "converses", False))
    if photo is not None:
        assert agent is not None
        chat.start_package(replay_case, keep_history=conversational)
        async for name, data in analyze(agent, *photo, question, replay=replay, steps=steps, mcp=mcp):
            if name == "answer":
                chat.evidence = data
                continue
            if name == "reading":
                chat.reading = data
            if name == "tool_result" and data["tool"] == "check_recalls":
                chat.recall_since = data["inputs"].get("since_year")
            yield name, data

    if conversational:
        holder: dict[str, Any] = {}
        turn: dict[str, Any] = {}
        async for event in converse(
            agent, question, chat_context(chat), tuple(chat.history), mcp=mcp, steps=steps, holder=holder,
            on_tool_result=lambda name, arguments, result: record_tool_result(chat, name, arguments, result, turn),
        ):
            yield event
        if "answer" in holder:
            message = holder["answer"]
            chat.history.extend(({"role": "user", "content": question}, {"role": "assistant", "content": message}))
            shown = (
                {"status": "identified", "label": turn["label"], "recall_check": turn.get("recall_check")}
                if turn.get("label") else chat.evidence
            )
            yield "answer", {
                "status": "needs_photo", **shown, "message": message,
                "answered_by": "model", "sources": holder["sources"], "tools_used": holder["tools_used"],
                "data_mode": "replay" if replay else "live",
            }
            return
        # The model could not answer (e.g. rate-limited); fall back to the label rules below.

    label = chat.evidence.get("label")
    different_product = bool(label and mentions_different_product(question, label))
    answer_prompt = question
    if photo is None and chat.evidence.get("recall_check") and RECALL_SCOPE_FOLLOWUP.fullmatch(question):
        answer_prompt = f"Check recalls {question}"

    if photo is None and agent is not None and label and not different_product and wants_recall(answer_prompt):
        since_match = RECALL_SINCE.search(question)
        existing = chat.evidence.get("recall_check")
        since = int(since_match[1]) if since_match else None
        refresh = RECALL_REFRESH.search(question)

        if not existing or existing.get("status") == "error" or refresh or (since_match and since != chat.recall_since):
            assert chat.reading is not None
            fields = {name: value for name, value in chat.reading.items() if name != "data_mode"}
            fields["since_year"] = since if since_match or refresh else chat.recall_since
            reading = Reading.model_validate(fields)
            request = recall_request(reading, label)
            reason = "A follow-up asks about recalls for the label already verified in this chat."
            holder: dict[str, Any] = {}
            async for event in open_mcp(mcp, steps, holder):
                yield event
            async for event in model_tool_request(agent, request, steps, reason, holder):
                yield event
            if "error" in holder:
                raise holder["error"]
            async for event in mcp_tool_call(mcp, request.name, request.arguments, steps, holder):
                yield event
            result = holder["result"]
            chat.recall_since = reading.since_year
            chat.evidence = format_answer({"found": True, "label": label}, result)

    compose = steps.start("agent", "compose_answer", "Compose answer from verified evidence", {
        "question": answer_prompt, "evidence": evidence_summary(chat.evidence),
    })
    started = perf_counter()
    yield "step_start", compose
    recorder = SelectionRecorder(agent)
    message = await answer_question(
        answer_prompt, chat.evidence, reading=chat.reading, history=tuple(chat.history), agent=recorder,
    )
    if recorder.calls:
        output: dict[str, Any] = {
            "method": "Model selected label excerpts; the server quotes them unchanged.",
            "model_call": {"provider": steps.provider, **recorder.calls[-1]},
        }
    else:
        output = {"method": "Answered from verified label fields by rule, without a model call."}
    yield "step_result", Steps.finish(compose, started, "ok", output)
    if different_product and photo is None:
        chat.start_package(None)
    chat.history.extend(({"role": "user", "content": question}, {"role": "assistant", "content": message}))
    yield "answer", {
        "status": "needs_photo",
        **({} if different_product else chat.evidence),
        "message": message,
        "answered_by": "rules",
        "data_mode": "replay" if replay else "live",
    }
