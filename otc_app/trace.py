"""Step records for the live trace.

Every turn streams its steps in order. Model and agent steps use
``step_start``/``step_result`` events; MCP tool calls keep the
``tool_start``/``tool_result`` events. All of them share one id sequence,
so the client can show a single ordered timeline.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Literal

StepKind = Literal["model", "mcp", "agent"]


class Steps:
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.count = 0

    def next_id(self) -> int:
        self.count += 1
        return self.count

    def start(self, kind: StepKind, step: str, label: str, inputs: dict[str, Any]) -> dict[str, Any]:
        call = {"id": self.next_id(), "kind": kind, "step": step, "label": label, "inputs": inputs}
        if kind == "model":
            call["provider"] = self.provider
        return call

    @staticmethod
    def finish(call: dict[str, Any], started: float, status: str, output: Any) -> dict[str, Any]:
        return {**call, "status": status, "output": output, "elapsed_ms": round((perf_counter() - started) * 1000)}


def provider_name(agent: Any, replay: bool) -> str:
    if replay:
        return "replay (recorded transcription)"
    return f"Gemini · {getattr(agent, 'model', 'unknown model')}"
