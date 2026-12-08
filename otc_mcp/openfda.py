from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

FDA_URL = "https://api.fda.gov"


class FDAError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SearchResult:
    records: list[dict[str, Any]]
    total: int


class OpenFDA:
    def __init__(self, client: httpx.AsyncClient, api_key: str | None = None):
        self.client = client
        self.api_key = api_key

    async def search(
        self, endpoint: str, query: str, *, limit: int = 25, sort: str | None = None
    ) -> SearchResult:
        params: dict[str, str | int] = {"search": query, "limit": limit}
        if sort:
            params["sort"] = sort
        if self.api_key:
            params["api_key"] = self.api_key
        try:
            response = await self.client.get(f"{FDA_URL}/drug/{endpoint}.json", params=params)
        except httpx.TimeoutException as exc:
            raise FDAError("timeout", "The openFDA request timed out.") from exc
        except httpx.RequestError as exc:
            raise FDAError("network_error", "Could not connect to openFDA.") from exc

        if response.status_code == 429:
            raise FDAError("rate_limited", "openFDA rate-limited the request. Try again later.")
        if response.status_code == 501 and self.payload(response).get("error") == {"code": "REPLAY_MISS"}:
            raise FDAError("replay_miss", "This query has no recorded replay response.")
        if response.status_code == 404:
            error = self.payload(response).get("error")
            if isinstance(error, dict) and (
                error.get("code") == "NOT_FOUND" or error.get("message") == "No matches found!"
            ):
                return SearchResult([], 0)
        if not response.is_success:
            raise FDAError("upstream_error", f"openFDA returned HTTP {response.status_code}.")

        data = self.payload(response)
        records = data.get("results")
        if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
            raise FDAError("invalid_response", "openFDA returned an unexpected search response.")
        meta = data.get("meta", {})
        summary = meta.get("results", {}) if isinstance(meta, dict) else {}
        total = summary.get("total") if isinstance(summary, dict) else None
        return SearchResult(records, max(total, len(records)) if isinstance(total, int) else len(records))

    @staticmethod
    def payload(response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise FDAError("invalid_response", "openFDA returned an unreadable response.") from exc
        if not isinstance(body, dict):
            raise FDAError("invalid_response", "openFDA returned an unexpected response.")
        return body


def phrase(field: str, value: str) -> str:
    quoted = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'{field}:"{quoted}"'


def normalized(value: str | None) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").lower()))


def normalized_labeler(value: str | None) -> str:
    words = normalized(value).split()
    while words and words[-1] in {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation"}:
        words.pop()
    return " ".join(words)


def canonical_ndc(value: str | None) -> tuple[str, ...]:
    code = (value or "").strip()
    if re.fullmatch(r"[0-9]{11}", code):
        code = f"{code[:5]}-{code[5:9]}-{code[9:]}"
    if not re.fullmatch(r"[0-9]{4,5}-[0-9]{3,4}(?:-[0-9]{1,2})?", code):
        return ()
    return tuple(str(int(part)) for part in code.split("-"))
