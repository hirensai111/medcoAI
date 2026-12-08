from __future__ import annotations

from typing import Any, Literal
from urllib.parse import quote

from .openfda import OpenFDA, canonical_ndc, normalized, normalized_labeler, phrase

SearchBy = Literal["brand", "generic"]
OTC = "human otc drug"


def product_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "brand": record.get("brand_name"),
        "generic": record.get("generic_name"),
        "manufacturer": record.get("labeler_name"),
        "product_type": record.get("product_type"),
        "product_ndc": record.get("product_ndc"),
        "dosage_form": record.get("dosage_form"),
        "active_ingredients": [
            {"name": item.get("name"), "strength": item.get("strength")}
            for item in (record.get("active_ingredients") or [])
        ],
    }


def package_codes(record: dict[str, Any]) -> set[tuple[str, ...]]:
    return {
        canonical_ndc(package.get("package_ndc"))
        for package in (record.get("packaging") or [])
    }


def matches_strength(record: dict[str, Any], strength: str | None) -> bool:
    if not strength:
        return True
    # A single strength cannot resolve a multi-ingredient product on its own.
    seen = {normalized(item.get("strength")) for item in (record.get("active_ingredients") or [])}
    wanted = normalized(strength)
    return wanted in seen or f"{wanted} 1" in seen


def brand_names(record: dict[str, Any]) -> set[str]:
    return {
        normalized(record.get("brand_name")),
        normalized(record.get("brand_name_base")),
    } - {""}


def matches_name(observed: str, candidates: set[str], exact_package: bool) -> bool:
    if observed in candidates:
        return True
    # Carton qualifiers may be absent from FDA's brand field. Require a matching
    # package code before accepting a shortened brand or ingredient name.
    return exact_package and any(
        observed.startswith(f"{name} ") or name.startswith(f"{observed} ") for name in candidates
    )


def sections(record: dict[str, Any], *fields: str) -> list[str]:
    text = []
    for field in fields:
        values = record.get(field, [])
        if isinstance(values, str):
            values = [values]
        for value in values or []:
            clean = " ".join(value.split())
            if clean and clean not in text:
                text.append(clean)
    return text


def outcome(status: str, reason: str, **details: Any) -> dict[str, Any]:
    return {"status": status, "found": status == "found", "reason": reason, **details}


async def lookup_label(
    fda: OpenFDA,
    name: str,
    search_by: SearchBy,
    strength: str | None = None,
    manufacturer: str | None = None,
    package_ndc: str | None = None,
    observed_brand: str | None = None,
) -> dict[str, Any]:
    observed = normalized(name)
    package = canonical_ndc(package_ndc)
    if not observed or len(name) > 150:
        return outcome("error", "invalid_name")
    if package_ndc and len(package) != 3:
        return outcome("error", "invalid_package_ndc")

    field = "brand_name" if search_by == "brand" else "generic_name"
    query = phrase(field, name.strip())
    if package:
        # Include both the carton text and its 11-digit billing representation.
        ndc11 = "-".join(part.zfill(width) for part, width in zip(package, (5, 4, 2)))
        codes = {package_ndc.strip(), ndc11}
        if len(package_ndc.strip()) == 11 and "-" not in package_ndc:
            first, second, third = ndc11.split("-")
            codes.update({f"{first[1:]}-{second}-{third}", f"{first}-{second[1:]}-{third}", f"{first}-{second}-{third[1:]}"})
        query = " OR ".join(phrase("packaging.package_ndc", code) for code in sorted(codes))

    search = await fda.search("ndc", query, limit=100)
    if not search.records:
        return outcome("empty", "no_ndc_match")

    otc_records = [r for r in search.records if normalized(r.get("product_type")) == OTC]
    if not otc_records:
        status = "ambiguous" if search.total > len(search.records) else "outside_scope"
        return outcome(status, "no_verified_us_otc_candidate")

    candidates = []
    for record in otc_records:
        exact_package = bool(package) and package in package_codes(record)
        names = brand_names(record) if search_by == "brand" else {normalized(record.get(field))} - {""}
        if package and not exact_package:
            continue
        if not matches_name(observed, names, exact_package):
            continue
        if observed_brand and not matches_name(normalized(observed_brand), brand_names(record), exact_package):
            continue
        if not matches_strength(record, strength):
            continue
        if manufacturer and normalized_labeler(manufacturer) != normalized_labeler(record.get("labeler_name")):
            continue
        candidates.append(record)

    if search.total > len(search.records) and not package:
        return outcome("ambiguous", "search_result_limit", candidates=[product_summary(r) for r in candidates[:3]])
    if not candidates:
        return outcome("mismatch", "visible_details_differ", candidates=[product_summary(r) for r in otc_records[:3]])

    products = {r.get("product_ndc"): r for r in candidates}
    if len(products) != 1 or None in products or (
        search_by == "generic" and not package and not (manufacturer and strength)
    ):
        return outcome("ambiguous", "need_more_package_details", candidates=[product_summary(r) for r in candidates[:3]])

    product_ndc, product = next(iter(products.items()))
    label_result = await fda.search(
        "label", phrase("openfda.product_ndc", product_ndc), limit=10, sort="effective_time:desc"
    )
    expected_ndc = canonical_ndc(product_ndc)
    labels = [
        record for record in label_result.records
        if expected_ndc and expected_ndc in {
            canonical_ndc(code) for code in record.get("openfda", {}).get("product_ndc", [])
        }
    ]
    if not labels:
        return outcome("empty", "label_not_indexed", candidates=[product_summary(product)])

    label = labels[0]
    set_id = label.get("set_id") or next(iter(label.get("openfda", {}).get("spl_set_id", [])), None)
    return outcome(
        "found", "verified_us_otc_label",
        label={
            **product_summary(product),
            "package_ndc": package_ndc if package else None,
            "purpose": sections(label, "purpose") or sections(label, "indications_and_usage"),
            "uses": sections(label, "indications_and_usage"),
            "inactive_ingredients": sections(label, "inactive_ingredient"),
            "warnings": sections(label, "warnings", "do_not_use", "ask_doctor", "ask_doctor_or_pharmacist", "when_using", "stop_use", "pregnancy_or_breast_feeding", "keep_out_of_reach_of_children", "adverse_reactions"),
            "source_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={quote(set_id, safe='')}" if set_id else None,
        },
    )
