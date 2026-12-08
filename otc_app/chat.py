from __future__ import annotations

import re
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from secrets import token_urlsafe
from time import monotonic, perf_counter
from typing import Any

from mcp import Client

from .answers import answer_question, mentions_different_product
from .vision import Reading, VisionAgent
from .workflow import (
    analyze,
    format_answer,
    mcp_parameters,
    recall_request,
    request_arguments,
    tool_result,
    wants_recall,
)

CHAT_TTL_SECONDS = 30 * 60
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
    history: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=8))
    recall_since: int | None = None

    def start_package(self, replay_case: str | None) -> None:
        self.replay_case = replay_case
        self.reading = None
        self.evidence = {}
        self.history.clear()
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


async def chat_turn(
    chat: Conversation, question: str, *, agent: VisionAgent | None,
    photo: tuple[bytes, str] | None, replay: bool, replay_case: str | None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    label = chat.evidence.get("label")
    different_product = bool(label and mentions_different_product(question, label))
    answer_prompt = question
    if photo is None and chat.evidence.get("recall_check") and RECALL_SCOPE_FOLLOWUP.fullmatch(question):
        answer_prompt = f"Check recalls {question}"
    if photo is not None:
        assert agent is not None
        chat.start_package(replay_case)
        async for name, data in analyze(agent, *photo, question, replay=replay):
            if name == "answer":
                chat.evidence = data
                continue
            if name == "reading":
                chat.reading = data
            if name == "tool_result" and data["tool"] == "check_recalls":
                chat.recall_since = data["inputs"].get("since_year")
            yield name, data
        label = chat.evidence.get("label")
        different_product = bool(label and mentions_different_product(question, label))

    elif agent is not None and label and not different_product and wants_recall(answer_prompt):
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
            arguments = await request_arguments(agent, request)
            call = {"id": 1, "tool": request.name, "inputs": arguments}
            async with Client(mcp_parameters(replay), read_timeout_seconds=25) as client:
                start = perf_counter()
                yield "tool_start", call
                result = await tool_result(client, request.name, arguments)
                yield "tool_result", {**call, "result": result, "elapsed_ms": round((perf_counter() - start) * 1000)}
            chat.recall_since = reading.since_year
            chat.evidence = format_answer({"found": True, "label": label}, result)

    message = await answer_question(
        answer_prompt, chat.evidence, reading=chat.reading, history=tuple(chat.history), agent=agent,
    )
    if different_product and photo is None:
        chat.start_package(None)
    chat.history.extend(({"role": "user", "content": question}, {"role": "assistant", "content": message}))
    yield "answer", {
        "status": "needs_photo",
        **({} if different_product else chat.evidence),
        "message": message,
        "data_mode": "replay" if replay else "live",
    }
