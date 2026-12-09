from __future__ import annotations

import json
from pathlib import Path

import httpx


# Recorded selections of live openFDA prescription records for the sample prescription.
PRESCRIPTION_DRUGS = ("lisinopril", "atorvastatin", "metformin")
# Scripted no-match name for testing an unrecognised prescription line.
NO_MATCH_NAMES = ("zyvexa",)


def make_replay_transport() -> httpx.MockTransport:
    data = json.loads(Path(__file__).with_name("replay.json").read_text(encoding="utf-8"))

    def respond(request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        search = request.url.params.get("search", "").lower()
        prescribed = next((drug for drug in PRESCRIPTION_DRUGS if f'generic_name:"{drug}"' in search), None)
        if endpoint == "ndc.json" and prescribed:
            key = f"rx_{prescribed}_ndc"
        elif endpoint == "ndc.json" and any(f'"{name}"' in search for name in NO_MATCH_NAMES):
            key = None
        elif endpoint == "ndc.json":
            if "0065-1432-06" in search or '"systane ultra"' in search:
                key = "systane_ndc"
            elif "41167-4120-3" in search or '"fexofenadine hydrochloride"' in search:
                key = "allegra_ndc"
            elif '"dolo 650"' in search or '"dolo"' in search:
                key = "dolo_ndc"
            elif any(f'"{value}"' in search for value in (
                "allegra allergy", "saridon", "propyphenazone", "propyphenazone, paracetamol and caffeine"
            )):
                key = None
            else:
                return httpx.Response(501, json={"error": {"code": "REPLAY_MISS"}})
        elif endpoint == "label.json":
            key = {
                'openfda.product_ndc:"0065-1432"': "systane_label",
                'openfda.product_ndc:"41167-4120"': "allegra_label",
                'openfda.product_ndc:"0591-0407"': "rx_lisinopril_label",
                'openfda.product_ndc:"0093-5059"': "rx_atorvastatin_label",
                'openfda.product_ndc:"0378-7185"': "rx_metformin_label",
            }.get(search)
            if key is None:
                return httpx.Response(501, json={"error": {"code": "REPLAY_MISS"}})
        elif endpoint == "enforcement.json":
            if "systane" in search or "0065-1432-06" in search:
                key = "systane_recall"
                # Apply the date filter to the recorded recall as the live source does.
                lower = search.split("recall_initiation_date:[", 1)[-1][:8]
                if data[key]["recall_initiation_date"] < lower:
                    key = None
            elif "allegra" in search or "41167-4120-3" in search:
                key = None
            else:
                return httpx.Response(501, json={"error": {"code": "REPLAY_MISS"}})
        else:
            return httpx.Response(501, json={"error": {"code": "REPLAY_MISS"}})

        if key is None:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}})
        records = data[key] if isinstance(data[key], list) else [data[key]]
        return httpx.Response(200, json={"meta": {"results": {"total": len(records)}}, "results": records})

    return httpx.MockTransport(respond)
