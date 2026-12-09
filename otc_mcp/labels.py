from __future__ import annotations

import re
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


# ---------------------------------------------------------------- prescriptions
#
# A prescription names a drug, strength, and form, not a package: the pharmacy chooses
# the manufacturer. So a prescription item is matched to FDA records by ingredient and
# strength, and one matching product's label stands in for the group. Results say so.

PRESCRIPTION_SCOPE = {"human prescription drug", "human otc drug"}
PRESCRIPTION_TYPE = "human prescription drug"
MAX_PRESCRIPTION_ITEMS = 8
SECTION_LIMIT = 900
ABBREVIATIONS = {"hcl": "hydrochloride", "hctz": "hydrochlorothiazide", "apap": "acetaminophen", "asa": "aspirin"}
FORM_WORDS = {"tablet", "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps", "oral", "solution", "mg", "mcg"}
RELEASE_WORDS = {"er", "xr", "xl", "sr", "cr", "dr", "ec", "la", "extended", "delayed", "sustained", "controlled", "release"}
# Salt, ester, and hydrate words that do not change which drug it is ("atorvastatin calcium trihydrate").
SALT_WORDS = {
    "hydrochloride", "hydrobromide", "sulfate", "besylate", "maleate", "mesylate", "tartrate", "bitartrate",
    "succinate", "fumarate", "phosphate", "sodium", "calcium", "magnesium", "potassium", "acetate", "citrate",
    "carbonate", "hyclate", "trihydrate", "dihydrate", "monohydrate", "hemihydrate", "sesquihydrate", "anhydrous",
}


def drug_words(text: str | None) -> list[str]:
    words = [ABBREVIATIONS.get(word, word) for word in normalized(text).split()]
    return [word for word in words if word not in FORM_WORDS and word not in RELEASE_WORDS and not word.isdigit()]


def brand_key(text: str | None) -> str:
    """A brand without strength, form, or release words: "Lipitor 20 mg tablet" -> "lipitor"."""
    return " ".join(drug_words(text))


def core_words(text: str | None) -> set[str]:
    """Words that identify the drug. If every word is a salt word ("calcium acetate"), all of them count."""
    words = set(drug_words(text))
    return (words - SALT_WORDS) or words


def matches_prescribed_name(written: str, record: dict[str, Any]) -> bool:
    """A record matches if the written name is its brand, or names every active ingredient in full.

    "Lisinopril" matches a lisinopril-only product but not lisinopril/hydrochlorothiazide, and
    "Insulin glargine" does not match insulin lispro.
    """
    if brand_key(written) in {brand_key(name) for name in brand_names(record)}:
        return True
    wanted = set(drug_words(written))
    ingredients = [core_words(item.get("name")) for item in (record.get("active_ingredients") or [])]
    ingredients = [words for words in ingredients if words]
    return bool(ingredients) and all(words <= wanted for words in ingredients)


def is_extended_release(text: str | None) -> bool:
    return bool(set(normalized(text).split()) & (RELEASE_WORDS - {"release"}))


def plain_strength(strength: str | None) -> str | None:
    """"1,000 mg" -> "1000 mg", so it compares with openFDA's "1000 mg/1"."""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", strength) if strength else strength


def strength_filter(strength: str | None) -> str | None:
    """openFDA writes solid-dose strengths as "10 mg/1"; filter on that when the format is clear."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mg|mcg|g)\s*", plain_strength(strength) or "", re.I)
    return phrase("active_ingredients.strength", f"{match[1]} {match[2].lower()}/1") if match else None


def generic_query(name: str) -> str:
    """Search generics by every identifying word, so "insulin glargine" is not searched as "insulin"."""
    words = sorted(core_words(name)) or drug_words(name)[:1]
    return " AND ".join(phrase("generic_name", word) for word in words)


def capped(texts: list[str], limit: int = SECTION_LIMIT) -> str | None:
    """Join label text and cut it at a sentence boundary near the limit."""
    text = " ".join(texts).strip()
    if len(text) <= limit:
        return text or None
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[: end + 1] if end > limit // 2 else cut).rstrip() + " …"


def prescription_label_fields(label: dict[str, Any]) -> dict[str, Any]:
    """Label sections that answer common questions. Dosing sections are left out on purpose."""
    fields = {
        "uses": capped(sections(label, "indications_and_usage")),
        "purpose": capped(sections(label, "purpose")),
        "boxed_warning": capped(sections(label, "boxed_warning")),
        "contraindications": capped(sections(label, "contraindications", "do_not_use")),
        "warnings": capped(sections(label, "warnings_and_cautions") or sections(label, "warnings", "ask_doctor", "when_using", "stop_use")),
        "drug_interactions": capped(sections(label, "drug_interactions")),
        "common_side_effects": capped(sections(label, "adverse_reactions")),
        "pregnancy": capped(sections(label, "pregnancy", "pregnancy_or_breast_feeding"), 500),
    }
    return {key: value for key, value in fields.items() if value}


async def lookup_prescription_label(
    fda: OpenFDA, name: str, strength: str | None = None, dosage_form: str | None = None,
) -> dict[str, Any]:
    words = drug_words(name)
    if not words or len(name) > 150:
        return outcome("error", "invalid_name")
    strength = plain_strength(strength)
    scope_query = f"({phrase('brand_name', brand_key(name))} OR ({generic_query(name)}))"
    strength_query = strength_filter(strength)
    search = await fda.search("ndc", f"{scope_query} AND {strength_query}" if strength_query else scope_query, limit=100)
    records = [r for r in search.records if normalized(r.get("product_type")) in PRESCRIPTION_SCOPE]
    named = [r for r in records if matches_prescribed_name(name, r)]
    matching = [r for r in named if matches_strength(r, strength)]

    if not matching:
        if strength_query and not named:
            # Tell "this drug, but not at that strength" apart from "no such drug".
            search = await fda.search("ndc", scope_query, limit=100)
            named = [
                r for r in search.records
                if normalized(r.get("product_type")) in PRESCRIPTION_SCOPE and matches_prescribed_name(name, r)
            ]
        if named and search.total > len(search.records):
            # The right strength may sit beyond the records returned, so don't claim it is missing.
            return outcome("ambiguous", "too_many_products", candidates=[product_summary(r) for r in named[:3]])
        if named:
            return outcome("mismatch", "strength_not_found", candidates=[product_summary(r) for r in named[:3]])
        return outcome("empty", "no_matching_product")

    # Prefer products that fit what was written: the same release type (ER vs IR), the same
    # dosage form, and prescription products over OTC ones. Each preference only narrows.
    wanted_extended = is_extended_release(name) or is_extended_release(dosage_form)
    preferences = [
        lambda r: is_extended_release(r.get("dosage_form")) == wanted_extended,
        lambda r: normalized(r.get("product_type")) == PRESCRIPTION_TYPE,
    ]
    if dosage_form:
        form = set(normalized(dosage_form).split()) - {"oral", "film", "coated"} - RELEASE_WORDS
        preferences.insert(1, lambda r: bool(form & set(normalized(r.get("dosage_form")).split())))
    for prefer in preferences:
        matching = [r for r in matching if prefer(r)] or matching

    match_level = "ingredient_and_strength" if strength else "ingredient_only"
    note = (
        "Matched by ingredient and strength. The pharmacy's product may come from a different manufacturer; the label content is equivalent."
        if strength else
        "Matched by ingredient only, because no strength was written. Label sections are general to the drug."
    )
    matching.sort(key=lambda r: r.get("product_ndc") or "")
    for product in matching[:3]:
        result = await fda.search(
            "label", phrase("openfda.product_ndc", product.get("product_ndc") or ""), limit=1, sort="effective_time:desc",
        )
        if result.records:
            label = result.records[0]
            set_id = label.get("set_id") or next(iter(label.get("openfda", {}).get("spl_set_id", [])), None)
            return outcome(
                "found", f"matched_{match_level}",
                match_level=match_level,
                matching_products=len(matching) if search.total <= len(search.records) else f"{len(matching)}+",
                note=note,
                label={
                    **product_summary(product),
                    **prescription_label_fields(label),
                    "source_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={quote(set_id, safe='')}" if set_id else None,
                },
            )
    return outcome("empty", "label_not_indexed", candidates=[product_summary(r) for r in matching[:3]])
