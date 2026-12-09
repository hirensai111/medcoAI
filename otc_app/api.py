from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from .chat import ChatBusy, ChatStore, ChatStoreFull, chat_turn
from .mcp_connection import McpConnection
from .replay import READINGS, ReplayVisionAgent
from .vision import DEFAULT_MODEL, AnalysisError, GeminiVisionAgent
from .workflow import analyze

Mode = Literal["live", "replay"]
MAX_IMAGE_BYTES = 8 * 1024 * 1024
WEB = Path(__file__).with_name("web")
WEB_ASSETS = {"styles.css": "text/css", "app.js": "text/javascript"}
DEMO_FILES = {
    "allegra-package": "allegra-180.png",
    "confirmed-recall-lot": "systane-lot.png",
    "generic-fallback": "allegra-180.png",
    "no-label-match": "saridon.png",
    "non-medicine": "candy-wrapper.png",
    "wrong-strength": "dolo-650.png",
    "prescription-batch": "sample-prescription.png",
}
logger = logging.getLogger(__name__)


def mime_type_for(image: bytes) -> str:
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"RIFF") and image[8:12] == b"WEBP":
        return "image/webp"
    if image.startswith(b"%PDF-"):
        return "application/pdf"
    raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP photo, or a PDF.")


def event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def read_photo(image: UploadFile) -> tuple[bytes, str]:
    try:
        photo = await image.read(MAX_IMAGE_BYTES + 1)
    finally:
        await image.close()
    if len(photo) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Use an image under 8 MiB.")
    return photo, mime_type_for(photo)


def streamed(stream: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        stream, media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def create_app(mode: Mode = "replay") -> FastAPI:
    if mode not in {"replay", "live"}:
        raise ValueError("OTC_MODE must be 'replay' or 'live'.")
    mcp = McpConnection(replay=mode == "replay")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # The MCP server starts on the first question and is reused after that.
        yield
        await mcp.close()

    app = FastAPI(title="MedCoAI", lifespan=lifespan)
    app.state.mcp = mcp
    chats = ChatStore()

    @app.get("/", include_in_schema=False)
    async def homepage() -> FileResponse:
        return FileResponse(WEB / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{asset}", include_in_schema=False)
    async def web_asset(asset: str) -> FileResponse:
        if asset not in WEB_ASSETS:
            raise HTTPException(status_code=404)
        return FileResponse(WEB / asset, media_type=WEB_ASSETS[asset], headers={"Cache-Control": "no-cache"})

    @app.get("/demo-images/{case}", include_in_schema=False)
    async def demo_image(case: str) -> FileResponse:
        if mode != "replay" or case not in DEMO_FILES:
            raise HTTPException(status_code=404)
        return FileResponse(WEB / "demo" / DEMO_FILES[case], media_type="image/png")

    @app.get("/health")
    async def health(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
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
        photo, mime_type = await read_photo(image)
        if not question.strip():
            raise HTTPException(status_code=422, detail="Enter a question about the medicine.")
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
                    async for name, data in analyze(agent, photo, mime_type, question, replay=mode == "replay", mcp=mcp):
                        yield event(name, data)
            except AnalysisError as error:
                yield event("error", {"code": error.code, "message": str(error)})
            except Exception as error:
                logger.error("Analysis interrupted by %s", type(error).__name__)
                yield event("error", {"code": "analysis_unavailable", "message": "The analysis could not be completed."})

        return streamed(stream())

    @app.post("/chat", response_class=StreamingResponse)
    async def chat(
        question: Annotated[str, Form(min_length=1, max_length=1000)],
        image: UploadFile | None = None,
        conversation_id: Annotated[str | None, Form(max_length=128)] = None,
        replay_case: Annotated[str | None, Form()] = None,
    ) -> StreamingResponse:
        photo = await read_photo(image) if image is not None else None
        question = question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Enter a question about the medicine.")
        if mode == "replay" and photo is not None and replay_case not in READINGS:
            raise HTTPException(status_code=422, detail="Select a valid replay case from GET /health.")
        if replay_case and (mode != "replay" or photo is None):
            raise HTTPException(status_code=422, detail="Replay cases are available only for replay photo turns.")
        key = os.getenv("GEMINI_API_KEY") if mode == "live" else None
        if mode == "live" and photo is not None and not key:
            raise HTTPException(status_code=503, detail="Set GEMINI_API_KEY on the server to enable live vision.")
        try:
            conversation, context_expired = chats.acquire(conversation_id)
        except ChatBusy as error:
            raise HTTPException(status_code=409, detail="Wait for the current reply before sending another.") from error
        except ChatStoreFull as error:
            raise HTTPException(status_code=503, detail="MedCoAI is busy. Please try again shortly.") from error

        async def stream() -> AsyncIterator[str]:
            try:
                yield event("session", {"conversation_id": conversation.id, "context_expired": context_expired})
                if context_expired and photo is None:
                    yield event("answer", {
                        "status": "needs_photo", "data_mode": mode,
                        "message": "The earlier package details are no longer available. Attach its photo again and I’ll help with your question.",
                    })
                    return
                async with httpx.AsyncClient(timeout=30) as http:
                    active_case = replay_case or conversation.replay_case
                    if mode == "replay":
                        agent = ReplayVisionAgent(active_case) if active_case else None
                    else:
                        agent = GeminiVisionAgent(http, key, os.getenv("GEMINI_MODEL") or DEFAULT_MODEL) if key else None
                    async for name, data in chat_turn(
                        conversation, question, agent=agent, photo=photo, replay=mode == "replay",
                        replay_case=replay_case, mcp=mcp,
                    ):
                        yield event(name, data)
            except AnalysisError as error:
                yield event("error", {"code": error.code, "message": str(error)})
            except Exception as error:
                logger.error("Chat interrupted by %s", type(error).__name__)
                yield event("error", {"code": "chat_unavailable", "message": "The reply could not be completed."})
            finally:
                chats.release(conversation)

        return streamed(stream())

    return app


app = create_app(os.getenv("OTC_MODE", "replay"))
