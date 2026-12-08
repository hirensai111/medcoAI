from __future__ import annotations

import re
from datetime import date
from typing import Any
from urllib.parse import urlencode

from .openfda import FDA_URL, OpenFDA, canonical_ndc, normalized, normalized_labeler, phrase

FIRST_YEAR = 2004
NDC_IN_TEXT = r"\b[0-9]{4,5}-[0-9]{3,4}(?:-[0-9]{1,2})?\b"


def record_package_codes(record: dict[str, Any]) -> set[tuple[str, ...]]:
    raw_codes = f"{record.get('product_code') or ''} {record.get('product_description') or ''}"
    codes = re.findall(NDC_IN_TEXT, raw_codes)
    codes.extend((record.get("openfda") or {}).get("package_ndc") or [])
    return {parts for code in codes if len(parts := canonical_ndc(code)) == 3}


def matches_package_text(
    record: dict[str, Any], name: str, manufacturer: str | None, package_size: str | None
) -> bool:
    # Enforcement reports can omit NDCs. Require a brand, company, and count
    # in the report before treating the free text as package evidence.
    description = normalized(record.get("product_description"))
    brand = set(normalized(name).split())
    company = normalized_labeler(manufacturer)
    size = normalized(package_size)
    firm = normalized_labeler(record.get("recalling_firm"))
    return (
        len(brand) >= 2
        and brand <= set(description.split())
        and bool(company)
        and (company == firm or f" {company} " in f" {description} ")
        and bool(size)
        and f" {size} " in f" {description} "
    )


def lot_evidence(record: dict[str, Any], lot: str | None) -> str:
    if not normalized(lot):
        return "unknown"
    info = f"{record.get('code_info') or ''}; {record.get('more_code_info') or ''}"
    # Read explicit lot identifiers only. An expiration date or another code
    # in the same field is not evidence that a lot was included.
    pattern = r"\b(?:lot|batch)\b\s*(?:no\.?|number|#)?\s*:?\s*" + re.escape(lot.strip()) + r"(?![A-Za-z0-9-])"
    if re.search(pattern, info, re.I):
        return "match"
    return "unknown"


def display_date(value: str | None) -> str | None:
    if value and re.fullmatch(r"\d{8}", value):
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return None


async def find_recalls(
    fda: OpenFDA,
    name: str,
    since_year: int | None = None,
    package_ndc: str | None = None,
    manufacturer: str | None = None,
    package_size: str | None = None,
    lot: str | None = None,
) -> dict[str, Any]:
    words = normalized(name).split()
    start = since_year if since_year is not None else FIRST_YEAR
    today = date.today()
    if not words or len(name) > 150:
        return {"status": "error", "reason": "invalid_name"}
    if not FIRST_YEAR <= start <= today.year:
        return {"status": "error", "reason": "invalid_since_year"}
    if package_ndc and len(canonical_ndc(package_ndc)) != 3:
        return {"status": "error", "reason": "invalid_package_ndc"}

    # Brand terms may appear with extra words between them in the description.
    identity = [
        " AND ".join(phrase("product_description", word) for word in dict.fromkeys(words)),
        phrase("openfda.brand_name", name.strip()),
    ]
    if package_ndc:
        identity.extend([
            phrase("openfda.package_ndc", package_ndc.strip()),
            phrase("product_description", package_ndc.strip()),
        ])
    identities = " OR ".join(f"({term})" for term in identity)
    query = f"({identities}) AND recall_initiation_date:[{start}0101 TO {today:%Y%m%d}]"
    search = await fda.search("enforcement", query, limit=100, sort="recall_initiation_date:desc")

    recalls = []
    observed_code = canonical_ndc(package_ndc)
    for record in search.records:
        codes = record_package_codes(record)
        evidence = None
        if observed_code in codes:
            evidence = "package_ndc"
        elif not (observed_code and codes) and matches_package_text(record, name, manufacturer, package_size):
            evidence = "brand_labeler_and_package_size"
        lot_match = lot_evidence(record, lot) if evidence else "unknown"
        recall_number = record.get("recall_number")
        source_url = f"{FDA_URL}/drug/enforcement.json?" + urlencode(
            {"search": phrase("recall_number", recall_number), "limit": 1}
        ) if recall_number else None
        recalls.append({
            "recall_number": recall_number,
            "date": display_date(record.get("recall_initiation_date")),
            "reason": record.get("reason_for_recall"),
            "classification": record.get("classification"),
            "status": record.get("status"),
            "product_description": record.get("product_description"),
            "lot_information": record.get("code_info"),
            "package_match": evidence is not None,
            "package_evidence": evidence,
            "lot_match": lot_match,
            "source_url": source_url,
        })

    return {
        "status": "found" if recalls else "empty",
        "recalls": recalls,
        "coverage": {"from": f"{start}-01-01", "through": today.isoformat(), "source": "openFDA enforcement"},
        "truncated": search.total > len(search.records),
    }
