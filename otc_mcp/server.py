from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import httpx
from mcp.server import MCPServer

from .labels import SearchBy, lookup_label
from .openfda import FDAError, OpenFDA
from .recalls import find_recalls
from .replay import make_replay_transport


def create_server(*, replay: bool = False) -> MCPServer:
    server = MCPServer(
        "OTC Medicine Labels and Recalls",
        instructions="Look up U.S. OTC labels before checking recalls. Report source facts and preserve uncertainty.",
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

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the OTC medicine MCP server over stdio.")
    parser.add_argument("--replay", action="store_true", help="Use recorded sample data and scripted test outcomes.")
    args = parser.parse_args()
    # httpx logs URLs at INFO, and the optional FDA key is a query parameter.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    create_server(replay=args.replay).run(transport="stdio")


if __name__ == "__main__":
    main()
