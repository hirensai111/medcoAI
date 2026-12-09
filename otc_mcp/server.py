from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Any

import httpx
from mcp.server import MCPServer
from pydantic import BaseModel, Field

from .labels import MAX_PRESCRIPTION_ITEMS, SearchBy, lookup_label, lookup_prescription_label
from .openfda import FDAError, OpenFDA
from .recalls import find_recalls
from .replay import make_replay_transport


BATCH_CONCURRENCY = 3
RATE_LIMIT_PAUSE_SECONDS = 1.5
logger = logging.getLogger(__name__)


class PrescribedItem(BaseModel):
    """One medicine line from a prescription, as written. Carries no patient details."""

    name: str = Field(min_length=1, max_length=150, description="Drug name exactly as written, e.g. Metformin HCl.")
    strength: str | None = Field(default=None, max_length=60, description="Strength as written, e.g. 500 mg.")
    dosage_form: str | None = Field(default=None, max_length=60, description="Form as written, e.g. tablet.")


async def verify_batch(fda: OpenFDA, items: list[PrescribedItem]) -> dict[str, Any]:
    """Look up every item, at most BATCH_CONCURRENCY at a time, and never let one item sink the batch."""
    # openFDA allows about 40 requests a minute without a key, and each item takes 1-5.
    gate = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def verify(item: PrescribedItem) -> dict[str, Any]:
        async with gate:
            for attempt in range(2):
                try:
                    return await lookup_prescription_label(fda, item.name, item.strength, item.dosage_form)
                except FDAError as error:
                    if error.code == "rate_limited" and attempt == 0:
                        await asyncio.sleep(RATE_LIMIT_PAUSE_SECONDS)
                        continue
                    return {"status": "error", "found": False, "reason": error.code, "message": str(error)}
                except Exception:
                    # One malformed record must not sink the whole batch. Log the type only.
                    logger.error("Prescription item lookup failed", exc_info=True)
                    return {"status": "error", "found": False, "reason": "lookup_failed",
                            "message": "The FDA lookup for this item failed."}
            return {"status": "error", "found": False, "reason": "rate_limited", "message": "openFDA rate-limited the request."}

    results = await asyncio.gather(*(verify(item) for item in items))
    found = sum(1 for result in results if result.get("found"))
    if found == len(results):
        status = "found"
    elif found:
        status = "partial"
    else:
        status = "error" if all(result["status"] == "error" for result in results) else "empty"
    return {
        "status": status, "found_count": found,
        "results": [{"item": item.model_dump(exclude_none=True), **result} for item, result in zip(items, results)],
    }


def create_server(*, replay: bool = False) -> MCPServer:
    server = MCPServer(
        "MedCoAI",
        instructions=(
            "Look up U.S. OTC labels before checking recalls. For a prescription, verify every item at once "
            "with lookup_prescription_labels. Report source facts and preserve uncertainty."
        ),
    )
    transport = make_replay_transport() if replay else None
    mode = "replay" if replay else "live"
    api_key = None if replay else os.getenv("OPENFDA_API_KEY")

    @server.tool()
    async def lookup_drug_label(
        name: str,
        search_by: SearchBy,
        strength: str | None = None,
        manufacturer: str | None = None,
        package_ndc: str | None = None,
        observed_brand: str | None = None,
    ) -> dict[str, Any]:
        """Find a U.S. OTC drug label using a brand or generic name.

        Pass the strength, labeler and package NDC only if visible. For a
        generic retry, pass the observed brand separately when readable.
        Only a result with found=true confirms a label match.
        """
        async with httpx.AsyncClient(timeout=8, transport=transport) as client:
            try:
                result = await lookup_label(
                    OpenFDA(client, api_key), name, search_by, strength, manufacturer, package_ndc, observed_brand
                )
            except FDAError as error:
                result = {"status": "error", "found": False, "reason": error.code, "message": str(error)}
        return {"data_mode": mode, **result}

    @server.tool()
    async def check_recalls(
        name: str,
        since_year: int | None = None,
        package_ndc: str | None = None,
        manufacturer: str | None = None,
        package_size: str | None = None,
        lot: str | None = None,
    ) -> dict[str, Any]:
        """Search FDA recalls for a U.S. OTC product after the label is verified.

        Use the full observed brand, including any variant, and package
        details. A returned record only applies to the photographed item
        when both package evidence and a matching affected lot are present.
        """
        async with httpx.AsyncClient(timeout=8, transport=transport) as client:
            try:
                result = await find_recalls(
                    OpenFDA(client, api_key), name, since_year, package_ndc, manufacturer, package_size, lot
                )
            except FDAError as error:
                result = {"status": "error", "reason": error.code, "message": str(error)}
        return {"data_mode": mode, **result}

    @server.tool()
    async def lookup_prescription_labels(items: list[PrescribedItem]) -> dict[str, Any]:
        """Verify every medicine on a prescription against FDA labels in one batch call.

        Pass each item's drug name, strength, and dosage form exactly as written, and
        nothing else from the prescription (no patient or prescriber details). Items are
        matched to U.S. prescription or OTC products by ingredient and strength, not by
        package. Returns one result per item, in order; only found=true confirms a label.
        """
        if not 1 <= len(items) <= MAX_PRESCRIPTION_ITEMS:
            return {
                "data_mode": mode, "status": "error", "reason": "batch_size",
                "message": f"Send between 1 and {MAX_PRESCRIPTION_ITEMS} items.",
            }
        async with httpx.AsyncClient(timeout=8, transport=transport) as client:
            return {"data_mode": mode, **await verify_batch(OpenFDA(client, api_key), items)}

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the MedCoAI MCP server over stdio.")
    parser.add_argument("--replay", action="store_true", help="Use recorded sample data and scripted test outcomes.")
    args = parser.parse_args()
    # httpx logs URLs at INFO, and the optional FDA key is a query parameter.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    create_server(replay=args.replay).run(transport="stdio")


if __name__ == "__main__":
    main()
