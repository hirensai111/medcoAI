"""One long-lived MCP client session, shared by every question.

Starting the MCP server is the slowest part of a turn (Python startup plus the
MCP handshake), so the app starts it once and reuses the session. The MCP
client is an anyio context manager that must be entered and exited in the same
task, so a dedicated background task owns it; request handlers only call its
methods, which MCP supports concurrently over one connection.

If the server exits or a call fails at the transport level, the connection is
reset and the next question starts a fresh server.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from time import monotonic
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STOP_TIMEOUT_SECONDS = 5
logger = logging.getLogger(__name__)


def mcp_parameters(replay: bool) -> StdioServerParameters:
    command = ["-m", "otc_mcp.server"]
    if replay:
        command.append("--replay")
    api_key = None if replay else os.getenv("OPENFDA_API_KEY")
    return StdioServerParameters(
        command=sys.executable, args=command, cwd=str(PROJECT_ROOT),
        env={"OPENFDA_API_KEY": api_key} if api_key else None,
    )


class McpConnection:
    def __init__(self, replay: bool) -> None:
        self.replay = replay
        self.command = "python -m otc_mcp.server" + (" --replay" if replay else "")
        self.server_name = "MedCoAI"
        self.tools: list[str] = []
        self.tool_specs: list[dict[str, Any]] = []
        self.starts = 0
        self.uses = 0
        self._client: Client | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None
        self._opened_at = 0.0
        self._lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        return self._client is not None and self._task is not None and not self._task.done()

    async def acquire(self) -> tuple[Client, dict[str, Any]]:
        """Return the open client, starting the server first if needed, with trace details."""
        async with self._lock:
            reused = self.is_open
            if not reused:
                await self._stop_task()
                await self._start()
            self.uses += 1
            assert self._client is not None
            details = {
                "server": self.server_name,
                "tools": list(self.tools),
                "connection": "reused" if reused else ("restarted" if self.starts > 1 else "started"),
                "transport": "stdio",
                "server_starts": self.starts,
                "questions_on_connection": self.uses,
            }
            if reused:
                details["open_for_s"] = round(monotonic() - self._opened_at, 1)
            return self._client, details

    async def reset(self) -> None:
        """Drop a connection that failed, so the next question starts a fresh server."""
        async with self._lock:
            await self._stop_task()

    async def close(self) -> None:
        await self.reset()

    async def _start(self) -> None:
        ready: asyncio.Future[Client] = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._own_session(ready, self._stop), name="mcp-session")
        try:
            self._client = await ready
        except BaseException:
            await self._stop_task()
            raise
        self.starts += 1
        self.uses = 0
        self._opened_at = monotonic()

    async def _own_session(self, ready: asyncio.Future[Client], stop: asyncio.Event) -> None:
        try:
            async with Client(mcp_parameters(self.replay), read_timeout_seconds=25) as client:
                listing = await client.list_tools()
                self.tools = [tool.name for tool in listing.tools]
                self.tool_specs = [
                    {"name": tool.name, "description": tool.description or "", "input_schema": tool.input_schema or {}}
                    for tool in listing.tools
                ]
                info = getattr(client, "server_info", None)
                self.server_name = getattr(info, "name", None) or "MedCoAI"
                ready.set_result(client)
                await stop.wait()
        except asyncio.CancelledError:
            if not ready.done():
                ready.cancel()
            raise
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                logger.warning("The MCP session closed unexpectedly: %s", type(error).__name__)
        finally:
            if self._task is asyncio.current_task():
                self._client = None

    async def _stop_task(self) -> None:
        task, stop = self._task, self._stop
        self._client = None
        self._task = None
        if task is None:
            return
        if stop is not None:
            stop.set()
        done, _ = await asyncio.wait({task}, timeout=STOP_TIMEOUT_SECONDS)
        if not done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        elif not task.cancelled():
            task.exception()  # Already logged or reported; read it so asyncio doesn't warn.
