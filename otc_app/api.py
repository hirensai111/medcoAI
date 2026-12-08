from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .replay import READINGS, ReplayVisionAgent
from .vision import DEFAULT_MODEL, AnalysisError, GeminiVisionAgent
from .workflow import analyze

Mode = Literal["live", "replay"]
MAX_IMAGE_BYTES = 8 * 1024 * 1024
logger = logging.getLogger(__name__)


def mime_type_for(image: bytes) -> str:
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"RIFF") and image[8:12] == b"WEBP":
        return "image/webp"
    raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP package photo.")


def event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(mode: Mode = "replay") -> FastAPI:
    if mode not in {"replay", "live"}:
        raise ValueError("OTC_MODE must be 'replay' or 'live'.")
    app = FastAPI(title="OTC Medicine Assistant")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "mode": mode,
            "vision_configured": mode == "live" and bool(os.getenv("GEMINI_API_KEY")),
            "replay_cases": list(READINGS) if mode == "replay" else [],
        }

    @app.post("/analyze", response_class=StreamingResponse)
    async def analyze_photo(
        image: UploadFile,
        question: Annotated[str, Form(min_length=1, max_length=1000)],
        replay_case: Annotated[str | None, Form()] = None,
    ) -> StreamingResponse:
        try:
            photo = await image.read(MAX_IMAGE_BYTES + 1)
        finally:
            await image.close()
        if not question.strip():
            raise HTTPException(status_code=422, detail="Enter a question about the medicine.")
        if len(photo) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Use an image under 8 MiB.")
        mime_type = mime_type_for(photo)
        key = None
        if mode == "replay":
            if replay_case not in READINGS:
                raise HTTPException(status_code=422, detail="Select a valid replay case from GET /health.")
        else:
            if replay_case is not None:
                raise HTTPException(status_code=422, detail="Replay cases are available in replay mode only.")
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise HTTPException(status_code=503, detail="Set GEMINI_API_KEY on the server to enable live vision.")

        async def stream() -> AsyncIterator[str]:
            try:
                async with httpx.AsyncClient(timeout=30) as http:
                    if mode == "replay":
                        agent = ReplayVisionAgent(replay_case)
                    else:
                        agent = GeminiVisionAgent(http, key, os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)
                    async for name, data in analyze(agent, photo, mime_type, question, replay=mode == "replay"):
                        yield event(name, data)
            except AnalysisError as error:
                yield event("error", {"code": error.code, "message": str(error)})
            except Exception as error:
                logger.error("Analysis interrupted by %s", type(error).__name__)
                yield event("error", {"code": "analysis_unavailable", "message": "The analysis could not be completed."})

        return StreamingResponse(
            stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app(os.getenv("OTC_MODE", "replay"))
