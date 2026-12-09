from __future__ import annotations

import sys
import unittest

import httpx
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from otc_mcp.openfda import FDAError, OpenFDA
from otc_mcp.recalls import find_recalls, lot_evidence


class ReplayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_through_stdio(self):
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "otc_mcp.server", "--replay"]
        )
        async with Client(params, read_timeout_seconds=15) as client:
            tools = (await client.list_tools()).tools
            self.assertEqual({tool.name for tool in tools}, {"lookup_drug_label", "check_recalls", "lookup_prescription_labels"})

            async def call(tool, arguments):
                result = await client.call_tool(tool, arguments)
                self.assertFalse(result.is_error)
                self.assertEqual(result.structured_content["data_mode"], "replay")
                return result.structured_content

            label = await call("lookup_drug_label", {
                "name": "Systane Ultra PF", "search_by": "brand",
                "manufacturer": "Alcon Laboratories", "package_ndc": "0065-1432-06",
            })
            self.assertTrue(label["found"])
            self.assertEqual(label["label"]["product_ndc"], "0065-1432")
            self.assertNotIn("directions", label["label"])

            recall_args = {
                "name": "Systane Ultra PF", "manufacturer": "Alcon Laboratories",
                "package_ndc": "0065-1432-06", "package_size": "25 vials",
            }
            recall = await call("check_recalls", {**recall_args, "lot": "10101"})
            self.assertEqual(recall["recalls"][0]["recall_number"], "D-0200-2025")
            self.assertTrue(recall["recalls"][0]["package_match"])
            self.assertEqual(recall["recalls"][0]["lot_match"], "match")
            recall = await call("check_recalls", recall_args)
            self.assertEqual(recall["recalls"][0]["lot_match"], "unknown")

            brand = await call("lookup_drug_label", {"name": "Allegra Allergy", "search_by": "brand"})
            self.assertEqual(brand["status"], "empty")
            generic = await call("lookup_drug_label", {
                "name": "fexofenadine hydrochloride", "search_by": "generic",
                "observed_brand": "Allegra Allergy", "strength": "180 mg",
                "package_ndc": "41167-4120-3",
            })
            self.assertTrue(generic["found"])
            empty = await call("check_recalls", {"name": "Allegra Allergy"})
            self.assertEqual(empty["recalls"], [])

            wrong = await call("lookup_drug_label", {
                "name": "Dolo", "search_by": "brand", "strength": "650 mg",
            })
            self.assertEqual(wrong["status"], "mismatch")
            self.assertFalse(wrong["found"])
            self.assertEqual(wrong["candidates"][0]["active_ingredients"][0]["strength"], "500 mg/1")
            missing = await call("lookup_drug_label", {
                "name": "propyphenazone", "search_by": "generic",
            })
            self.assertEqual(missing["status"], "empty")
            uncovered = await call("lookup_drug_label", {
                "name": "An unrecorded product", "search_by": "brand",
            })
            self.assertEqual(uncovered["reason"], "replay_miss")


class OpenFDAResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_404_no_match(self):
        def respond(request):
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await OpenFDA(client).search("label", 'openfda.brand_name:"example"')
        self.assertEqual(result.records, [])

    async def test_rate_limit(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(429))) as client:
            with self.assertRaises(FDAError) as caught:
                await OpenFDA(client).search("label", 'openfda.brand_name:"example"')
        self.assertEqual(caught.exception.code, "rate_limited")

    async def test_timeout(self):
        def respond(request):
            raise httpx.ReadTimeout("Timed out", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaises(FDAError) as caught:
                await OpenFDA(client).search("label", 'openfda.brand_name:"example"')
        self.assertEqual(caught.exception.code, "timeout")

    async def test_conflicting_package_code_blocks_lot_match(self):
        def respond(request):
            record = {
                "product_description": "Systane Ultra PF, 25 Vials, Alcon Laboratories",
                "code_info": "Lot 10101; Exp.09/30/2025",
                "openfda": {"package_ndc": ["0065-1432-05"]},
            }
            return httpx.Response(200, json={"results": [record]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            result = await find_recalls(
                OpenFDA(client), "Systane Ultra PF", package_ndc="0065-1432-06",
                manufacturer="Alcon Laboratories", package_size="25 vials", lot="10101",
            )
        self.assertFalse(result["recalls"][0]["package_match"])
        self.assertEqual(result["recalls"][0]["lot_match"], "unknown")

    def test_only_explicit_lot_identifiers_count(self):
        record = {"code_info": "Lot 101012; Exp. 09/30/2025; SKU 10101"}
        self.assertEqual(lot_evidence(record, "10101"), "unknown")
        self.assertEqual(lot_evidence(record, "101012"), "match")
