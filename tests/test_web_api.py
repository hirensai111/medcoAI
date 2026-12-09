import unittest

import httpx

from otc_app.api import create_app


class WebApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_workspace_and_static_assets_are_served(self):
        transport = httpx.ASGITransport(app=create_app("replay"))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            homepage = await client.get("/")
            self.assertEqual(homepage.status_code, 200)
            self.assertIn("MedCoAI", homepage.text)
            self.assertEqual(homepage.headers["cache-control"], "no-cache")
            for path, media_type in (("styles.css", "text/css"), ("app.js", "text/javascript")):
                with self.subTest(path=path):
                    asset = await client.get(f"/assets/{path}")
                    self.assertEqual(asset.status_code, 200)
                    self.assertTrue(asset.headers["content-type"].startswith(media_type))
                    self.assertEqual(asset.headers["cache-control"], "no-cache")
            self.assertEqual((await client.get("/assets/index.html")).status_code, 404)

    async def test_health_status_is_not_cached(self):
        transport = httpx.ASGITransport(app=create_app("live"))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["mode"], "live")
            self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_demo_can_run_through_analysis_in_replay_mode(self):
        transport = httpx.ASGITransport(app=create_app("replay"))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            samples = {}
            for case in (
                "allegra-package", "confirmed-recall-lot", "generic-fallback",
                "no-label-match", "non-medicine", "wrong-strength",
            ):
                with self.subTest(case=case):
                    sample = await client.get(f"/demo-images/{case}")
                    self.assertEqual(sample.status_code, 200)
                    self.assertEqual(sample.headers["content-type"], "image/png")
                    self.assertTrue(sample.content.startswith(b"\x89PNG\r\n\x1a\n"))
                    samples[case] = sample.content
            response = await client.post(
                "/analyze", files={"image": ("wrong-strength.png", samples["wrong-strength"], "image/png")},
                data={"question": "What is this?", "replay_case": "wrong-strength"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("event: tool_result", response.text)
            self.assertIn('"status": "mismatch"', response.text)
            self.assertNotIn('"tool": "check_recalls"', response.text)
            self.assertEqual((await client.get("/demo-images/unknown")).status_code, 404)

    async def test_demo_images_are_unavailable_in_live_mode(self):
        transport = httpx.ASGITransport(app=create_app("live"))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            self.assertEqual((await client.get("/demo-images/allegra-package")).status_code, 404)
            self.assertEqual((await client.get("/assets/demo/allegra-180.png")).status_code, 404)
