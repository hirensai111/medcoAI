from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .vision import AnalysisError, Reading
from .workflow import wants_recall

INDICATION = re.compile(r"\b(?:used for|is it for|purpose|uses|help(?:s)? with|reliev\w*|treat\w*|what does (?:it|this) do)\b", re.I)
ACTIVE = re.compile(
    r"\bingredients?\b|\bwhat(?:['’]s| is) in\b|\bwhat (?:does|is) .{0,45}\b(?:contain|made of)\b"
    r"|\bstrength\b|\bhow strong\b|\bhow many (?:milligrams|mg) (?:are |is )?in\b",
    re.I,
)
INACTIVE = re.compile(r"\binactive\b|\bexcipients?\b|\bfillers?\b", re.I)
ALL_INGREDIENTS = re.compile(r"\b(?:all ingredients|both active and inactive|full ingredient list)\b", re.I)
WARNING_TOPICS = (
    (r"\b(?:drows\w*|sleep\w*|sedat\w*|tired)\b", "drowsiness", r"drows\w*|sleep\w*|sedat\w*|tired"),
    (r"\b(?:pregnan\w*|breast[\s-]?feed\w*|nurs\w*)\b", "pregnancy or breast-feeding", r"pregnan\w*|breast[\s-]?feed\w*|nurs\w*"),
    (r"\bkidney\b", "kidney disease", r"kidney"),
    (r"\bliver\b", "liver problems", r"liver|hepatic"),
    (r"\b(?:children|kids?|child|years old|age limit)\b", "children", r"children|child|years old"),
    (r"\b(?:interaction\w*|juices?|antacids?|alcohol)\b", "interactions", r"antacid\w*|juice\w*|alcohol|interact\w*"),
)
WARNINGS = re.compile(r"\b(?:warnings?|side effects?|adverse (?:effects?|reactions?)|precautions?|risks?)\b", re.I)
PERSONAL_USE = re.compile(
    r"\b(?:how (?:much|many|often|long).{0,30}(?:take|use|give)|how (?:do|should) I (?:take|use)|"
    r"(?:can|should|could|may) (?:I|we|my \w+|a \w+|\w+ year old) (?:take|use|give|combine|mix)|"
    r"(?:dose|dosage|dosing)|(?:safe|okay|ok) (?:to take|to use|for me)|take .{0,18}(?:together|with|while))\b",
    re.I,
)
IDENTIFY = re.compile(r"\b(?:what (?:is this|medicine is this|drug is this|product is this)|identify|tell me about (?:this|it))\b", re.I)
PRODUCT_TARGETS = (
    re.compile(r"\bwhat(?:'s| is) in (.{1,60}?)(?=[?.!,]|\s+and\s+|$)", re.I),
    re.compile(r"\bwhat (?:is|are) (.{1,55}?) (?:used for|made of|side effects|warnings)\b", re.I),
    re.compile(r"\b(?:does|can|will|could) (.{1,50}?) (?:contain|help|cause|make|relieve|treat)\b", re.I),
    re.compile(r"(?:^|[?,;.!]\s+|\band\s+)(?:was|has|have|is) ([^?.!,;]{1,50}?) (?:ever been recalled|been recalled|recalled)\b", re.I),
    re.compile(r"\b(?:recall history|recalls?) (?:for|of) (.{1,50}?)(?=[?.!,]|\s+since\s+|$)", re.I),
    re.compile(r"\b(?:recall status for|recall history for|check if) (.{1,50}?) (?:was|has been) recalled\b", re.I),
    re.compile(r"\b(?:compare(?:d)? (?:it |this )?(?:to|with)|same as|different from) (.{1,50}?)(?=[?.!,]|$)", re.I),
)
REFERENCES = {
    "a", "my", "the", "it", "i", "we", "you", "this", "that", "one", "medicine",
    "drug", "medication", "product", "bottle", "box", "card", "package", "label", "tablet", "strip", "lot",
    "pill", "dose", "anything", "been", "ever", "is", "now", "its", "fda",
}
STRENGTH_VALUE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(mg|mcg|g)\b", re.I)
FDA_SYMPTOM_ITEMS = re.compile(
    r"runny nose|sneezing|itchy,\s*watery eyes|itching of (?:the )?nose or throat", re.I,
)


def clean_section(text: str, prefix: str = "") -> str:
    return re.sub(rf"^(?:{prefix})(?:\s*:\s*|\s+)", "", text.strip(), flags=re.I) if prefix else text.strip()


def sentence(text: str) -> str:
    return text if text.endswith((".", "?", "!")) else f"{text}."


def join_items(items: Sequence[str]) -> str:
    if len(items) < 2:
        return items[0] if items else ""
    if len(items) == 2:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def normalize_name(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.lower()))


def mentions_different_product(question: str, label: Mapping[str, Any]) -> bool:
    names = [label.get("brand"), label.get("generic"), *(item.get("name") for item in label.get("active_ingredients", []))]
    known = [set(normalize_name(name).split()) for name in names if name]
    verified_strengths = {
        match.group(0).lower().replace(" ", "")
        for item in label.get("active_ingredients", [])
        for match in STRENGTH_VALUE.finditer(item.get("strength") or "")
    }
    for pattern in PRODUCT_TARGETS:
        for found in pattern.finditer(question):
            strengths = {match.group(0).lower().replace(" ", "") for match in STRENGTH_VALUE.finditer(found[1])}
            if strengths and verified_strengths and not strengths <= verified_strengths:
                return True
            words = set(normalize_name(STRENGTH_VALUE.sub("", found[1])).split()) - REFERENCES
            words = {word for word in words if not word.isdecimal() and word not in {"mg", "ml", "is"}}
            if words and not any(words <= alias for alias in known):
                return True
    return False


def ingredient_answer(brand: str, label: Mapping[str, Any]) -> str:
    ingredients = label.get("active_ingredients") or []
    form = (label.get("dosage_form") or "").lower()
    unit = next((unit for unit in ("tablet", "capsule", "lozenge", "suppository", "patch") if form.startswith(unit)), "unit")
    descriptions = []
    for ingredient in ingredients:
        name = (ingredient.get("name") or "").strip()
        if not name:
            continue
        name = name.lower() if name.isupper() else name
        strength = (ingredient.get("strength") or "").strip()
        strength = re.sub(r"\s*/\s*1$", f" per {unit}", strength)
        descriptions.append(f"{name}, {strength}" if strength else name)

    if not descriptions:
        return f"The verified label for {brand} didn't provide an active-ingredient list in the fields I can read."
    verb = "ingredient in" if len(descriptions) == 1 else "ingredients in"
    return sentence(f"The active {verb} {brand} {'is' if len(descriptions) == 1 else 'are'} {join_items(descriptions)}")


def inactive_answer(brand: str, label: Mapping[str, Any]) -> str:
    ingredients = [clean_section(text, r"inactive ingredients?") for text in label.get("inactive_ingredients", [])]
    if not ingredients:
        return f"I couldn't find inactive ingredients in the verified fields for {brand}. Check the full Drug Facts label for the list."
    return sentence(f"The verified label for {brand} lists these inactive ingredients: {' '.join(ingredients)}")


def format_label_use(brand: str, usage: str) -> str:
    introduction, _, listing = usage.partition(":")
    items = FDA_SYMPTOM_ITEMS.findall(listing)
    # openFDA sometimes flattens a Drug Facts bullet list into a single line.
    # Only reformat a list when the extracted phrases account for all its text.
    item_text = " ".join(" ".join(item.split()) for item in items)
    source_text = " ".join(listing.rstrip(". ").split())
    if len(items) > 1 and item_text == source_text:
        introduction = re.sub(
            r"^temporarily relieves these symptoms", "it temporarily relieves symptoms", introduction, flags=re.I,
        )
        return f"{sentence(f'The {brand} label says {introduction}')}\n" + "\n".join(
            f"• {item[0].upper()}{item[1:]}" for item in items
        )
    return f"The {brand} label lists this use. {sentence(usage[0].upper() + usage[1:])}"


def use_answer(brand: str, label: Mapping[str, Any]) -> str:
    uses = [clean for text in label.get("uses", []) if (clean := clean_section(text, "uses?"))]
    if uses:
        return "\n\n".join(format_label_use(brand, usage) for usage in uses)
    purpose = [clean_section(text, "purpose") for text in label.get("purpose", [])]
    if purpose:
        return sentence(f"The {brand} label lists this purpose: {' '.join(purpose)}")
    return f"I couldn't find labeled uses for {brand} in the verified fields."


def relevant_warnings(label: Mapping[str, Any], pattern: str | None = None) -> list[str]:
    warnings = [clean_section(text, "warnings?") for text in label.get("warnings", [])]
    if pattern:
        warnings = [
            text for text in warnings
            if re.search(rf"\b(?:{pattern})\b", re.sub(r"\bnon[-\s]+drows\w*\b", "", text, flags=re.I), re.I)
        ]
    return sorted(
        (text for text in warnings if text and not any(other in text for other in warnings if other != text)),
        key=len,
    )


def recall_answer(brand: str, recall_check: Mapping[str, Any] | None) -> str:
    if not recall_check or recall_check.get("status") == "error":
        return f"I couldn't complete a recall check for {brand}."
    if recall_check.get("status") == "empty":
        coverage = recall_check.get("coverage") or {}
        start, end = coverage.get("from"), coverage.get("through")
        period = f" from {start} through {end}" if start and end else ""
        return f"I found no matching recalls for {brand} in the FDA records searched{period}."
    records = recall_check.get("recalls") or []
    match = next((row for row in records if row.get("package_match") and row.get("lot_match") == "match"), None)
    if match:
        reference = f" {match['recall_number']}" if match.get("recall_number") else ""
        reason = f" The listed reason is {match['reason'].rstrip('.')}." if match.get("reason") else ""
        return f"This {brand} package and lot match FDA recall{reference}.{reason}"
    return f"I found FDA recall reports related to {brand}, and couldn't confirm whether any applies to this package and lot."


def personal_use_answer(brand: str, label: Mapping[str, Any], topic: tuple[str, str, str] | None) -> str:
    if topic and (matching := relevant_warnings(label, topic[2])):
        return f"The verified {brand} label says: {sentence(matching[0])} A pharmacist can check how that applies to you."
    return f"A pharmacist or clinician can check whether {brand} is suitable for you. I can explain its verified label and warnings."


def requested_ingredient(question: str) -> str | None:
    match = re.search(
        r"\b(?:contains?|there(?: any)?)\s+([A-Z][A-Z0-9 -]{1,44}?)"
        r"(?: in (?:it|this)| among the ingredients)?[?. ]*$",
        question, re.I,
    )
    if not match:
        return None
    target = match[1].strip().lower()
    if re.search(r"\b(?:risks?|effects?|warnings?|recalls?|problems?|dangers?|precautions?|doses?)\b", target):
        return None
    return target


def specific_ingredient_answer(brand: str, label: Mapping[str, Any], ingredient: str) -> str:
    pattern = rf"(?<!\w){re.escape(ingredient)}(?!\w)"
    for item in label.get("active_ingredients", []):
        name = (item.get("name") or "").lower()
        if re.search(pattern, name):
            return f"The {brand} label lists {name} as an active ingredient."
    if any(re.search(pattern, line, re.I) for line in label.get("inactive_ingredients", [])):
        return f"The {brand} label lists {ingredient} among the inactive ingredients."
    return f"The {brand} ingredient information I have doesn't list {ingredient}. For allergy questions, check the full Drug Facts label and confirm with a pharmacist."


# ---------------------------------------------------------------- prescriptions

RX_TOGETHER = re.compile(r"\b(?:together|interact\w*|combin\w*|mix\w*|same time)\b", re.I)
RX_SIDE_EFFECTS = re.compile(r"\bside[\s-]?effects?\b|\badverse\b", re.I)
RX_DIRECTIONS = re.compile(r"\b(?:directions?|how (?:do|should) i take|when (?:do|should) i take|how often|dose|dosage|schedule)\b", re.I)
RX_RECALL = re.compile(r"\brecall\w*\b", re.I)
RX_USES = re.compile(INDICATION.pattern + r"|\bwhat(?:['’]s| is| are)\b.{0,40}\bfor\b", re.I)
SECTION_HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\s+)?(?:[A-Z][A-Z&,/()-]*\s+){1,6}(?=[A-Z][a-z]|\d)")
LOOKUP_PROBLEMS = {
    "mismatch": "I couldn't match that strength to an FDA-listed product",
    "empty": "I couldn't find it in the FDA records",
    "ambiguous": "the FDA lookup was inconclusive",
    "error": "the FDA lookup didn't complete",
}


LABEL_REFERENCES = re.compile(r"\s*\(\s*\d+(?:\.\d+)*(?:\s*,\s*\d+(?:\.\d+)*)*\s*\)|\s*\[\s*see [^\]]*\]", re.I)
SUBSECTION_TITLE = re.compile(r"^\d+(?:\.\d+)+\s+(?:[A-Z][A-Za-z-]*\s+){1,5}(?=[A-Z])")
# Pointer and boilerplate sentences that carry no facts on their own.
UNHELPFUL_SENTENCE = re.compile(
    r"(?:table \d|see full prescribing|because clinical trials|the following (?:adverse reactions|are discussed)|"
    r"(?:other|these) (?:sections|reactions are discussed))",
    re.I,
)


def label_sentence(text: str | None, limit: int = 300, count: int = 1) -> str | None:
    """Readable opening sentences of a label section: no heading, no "(1.1)" or "[see ...]"
    references, skipping pointer and boilerplate sentences, cut at a word boundary."""
    if not text:
        return None
    text = SECTION_HEADING.sub("", " ".join(text.split()), count=1)
    text = LABEL_REFERENCES.sub("", SUBSECTION_TITLE.sub("", text, count=1))
    sentences = [part.strip() for part in re.split(r"(?<=[a-z0-9)])\.\s+", text) if part.strip()]
    useful = [part for part in sentences if not UNHELPFUL_SENTENCE.match(part)] or sentences[:1]
    if not useful:
        return None
    pick = ". ".join(part.rstrip(".") for part in useful[:count]) + "."
    if len(pick) > limit:
        return pick[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"
    return pick


IGNORED_NAME_WORDS = {"hcl", "hydrochloride", "tablet", "tablets", "capsule", "capsules", "er", "xr", "xl", "sr", "mg"}


def drug_key_words(item: Mapping[str, Any]) -> list[set[str]]:
    """Ways a question can name this item: each written, generic, or brand name as a word set."""
    label = (item.get("lookup") or {}).get("label") or {}
    names = (item.get("name"), label.get("generic"), label.get("brand"))
    word_sets = [set(normalize_name(name).split()) - IGNORED_NAME_WORDS for name in names if name]
    return [words for words in word_sets if words]


def is_mentioned(item: Mapping[str, Any], question_words: set[str]) -> bool:
    return any(words <= question_words for words in drug_key_words(item))


def prescription_line(item: Mapping[str, Any], focus: str) -> str:
    name = " ".join(filter(None, (item.get("name"), item.get("strength"))))
    lookup = item.get("lookup") or {}
    label = lookup.get("label") or {}
    if focus == "directions":
        directions = item.get("directions")
        return f"• {name}: your prescription says “{directions}”." if directions else f"• {name}: I couldn't read directions for this one."
    if not lookup.get("found"):
        problem = LOOKUP_PROBLEMS.get(lookup.get("status"), "it couldn't be verified")
        return f"• {name}: {problem}, so I can't share FDA label details. Please confirm the name with your pharmacist."
    generic = label.get("generic") or item.get("name")
    if focus == "uses":
        detail = label_sentence(label.get("uses") or label.get("purpose"))
    elif focus == "warnings":
        boxed = label_sentence(label.get("boxed_warning"), limit=420, count=2)
        detail = (
            f"Boxed warning: {boxed} (See the full label for every warning.)" if boxed
            else label_sentence(label.get("warnings") or label.get("contraindications"), limit=420, count=2)
        )
    elif focus == "side_effects":
        detail = label_sentence(label.get("common_side_effects"))
    elif focus == "interactions":
        detail = label_sentence(label.get("drug_interactions"))
    else:
        detail = label_sentence(label.get("uses") or label.get("purpose"))
        directions = item.get("directions")
        if directions:
            detail = f"{detail or ''} Directions as written: “{directions}”.".strip()
    return f"• {name} ({generic}): {detail or 'the label I have does not cover this.'}"


def prescription_answer(question: str, prescription: Mapping[str, Any]) -> str:
    items = list(prescription.get("items") or [])
    if not items:
        return "I couldn't read any medicines from that prescription. Please upload a clearer photo or PDF."
    words = set(normalize_name(question).split())
    mentioned = [item for item in items if is_mentioned(item, words)]
    chosen = mentioned or items

    if RX_RECALL.search(question):
        return (
            "Recalls are tracked by product and lot, and a prescription doesn't show the lot number. "
            "Share a photo of the pharmacy bottle or box label with the lot visible and I'll check FDA recall records."
        )
    if RX_TOGETHER.search(question):
        lines = [prescription_line(item, "interactions") for item in chosen]
        return (
            "From the drug-interaction sections of their FDA labels:\n" + "\n".join(lines)
            + "\n\nYour prescriber chose these together; your pharmacist can check them against anything else you take, "
            "including OTC medicines and supplements."
        )
    if RX_DIRECTIONS.search(question):
        lines = [prescription_line(item, "directions") for item in chosen]
        return "\n".join(lines) + "\n\nFollow the directions on your pharmacy label, and ask your pharmacist if anything is unclear."
    for pattern, focus, intro in (
        (RX_SIDE_EFFECTS, "side_effects", "Common side effects listed on the FDA labels:"),
        (WARNINGS, "warnings", "Key warnings from the FDA labels:"),
        (RX_USES, "uses", "What the FDA labels say they're used for:"),
    ):
        if pattern.search(question):
            return intro + "\n" + "\n".join(prescription_line(item, focus) for item in chosen)

    found = sum(1 for item in items if (item.get("lookup") or {}).get("found"))
    count = len(items)
    header = f"Your prescription lists {count} medicine{'s' if count != 1 else ''}; {found} matched FDA labels:"
    ingredient_only = any((item.get("lookup") or {}).get("match_level") == "ingredient_only" for item in items)
    basis = (
        "I matched each one by ingredient, and by strength where it was written,"
        if ingredient_only else "I matched each one by ingredient and strength,"
    )
    omitted = prescription.get("lines_omitted") or 0
    more = f"\n\nIt lists {omitted} more medicine{'s' if omitted != 1 else ''} I didn't check; ask about those separately." if omitted else ""
    return (
        header + "\n" + "\n".join(prescription_line(item, "summary") for item in chosen)
        + f"\n\n{basis} so the label content applies even if your pharmacy's manufacturer differs. "
        "Ask me about uses, warnings, side effects, or taking them together." + more
    )


async def answer_question(
    question: str,
    evidence: Mapping[str, Any],
    *,
    reading: Reading | Mapping[str, Any] | None = None,
    history: Sequence[Mapping[str, str]] = (),
    agent: Any = None,
) -> str:
    question = question.strip()
    if re.fullmatch(r"(?:hi|hello|hey|good (?:morning|afternoon|evening))[\s!.?]*", question, re.I):
        return "Hi, I’m MedCoAI. Share a photo of a U.S. over-the-counter medicine and ask about its ingredients, uses, warnings, or recalls."
    if re.fullmatch(r"(?:thanks|thank you|thank you so much|got it)[\s!.?]*", question, re.I):
        return "You’re welcome. You can ask a follow-up or share another package photo."
    if evidence.get("prescription"):
        return prescription_answer(question, evidence["prescription"])

    label = evidence.get("label") if evidence.get("status") == "identified" else None
    notes = reading.model_dump() if isinstance(reading, Reading) else reading or {}
    if not label:
        if evidence.get("status") in {"empty", "mismatch", "outside_scope", "ambiguous"} and notes.get("generic") and ACTIVE.search(question):
            detail = join_items([
                ", ".join(filter(None, (item.get("name"), item.get("strength"))))
                for item in notes.get("ingredients", [])
            ]) or ", ".join(filter(None, (notes.get("generic"), notes.get("strength"))))
            return f"The package appears to say {detail}. I couldn't verify a matching U.S. OTC label for this package."
        return evidence.get("message") or "Share a clear photo of the medicine’s package so I can check its U.S. OTC label."

    brand = label.get("brand") or "this medicine"
    if mentions_different_product(question, label):
        return f"I have the verified label for {brand} in this chat. Share the other medicine’s package so I can verify its information."

    topic = next((topic for topic in WARNING_TOPICS if re.search(topic[0], question, re.I)), None)
    if PERSONAL_USE.search(question):
        return personal_use_answer(brand, label, topic)

    sections = []
    if (target := requested_ingredient(question)) and re.search(r"\b(?:does|is there|contains?)\b", question, re.I):
        sections.append(specific_ingredient_answer(brand, label, target))
    elif ALL_INGREDIENTS.search(question):
        sections.extend((ingredient_answer(brand, label), inactive_answer(brand, label)))
    elif INACTIVE.search(question):
        sections.append(inactive_answer(brand, label))
    elif ACTIVE.search(question):
        sections.append(ingredient_answer(brand, label))
    if INDICATION.search(question):
        sections.append(use_answer(brand, label))
    if topic or WARNINGS.search(question):
        warnings = relevant_warnings(label, topic[2] if topic else None)
        if warnings:
            sections.append(f"From the verified {brand} label:\n" + "\n".join(f"• {sentence(warning)}" for warning in warnings[:3]))
        elif topic:
            sections.append(f"The verified label warnings I have for {brand} don't mention {topic[1]}.")
        else:
            sections.append(f"I couldn't find warnings in the label fields available for {brand}.")
    if wants_recall(question):
        sections.append(recall_answer(brand, evidence.get("recall_check")))
    if sections:
        if IDENTIFY.search(question) and not ACTIVE.search(question):
            sections.insert(0, f"This package matches the U.S. OTC label for {brand}.")
        return "\n\n".join(sections)
    if IDENTIFY.search(question):
        return f"This package matches the U.S. OTC label for {brand}. {ingredient_answer(brand, label)}"

    select = getattr(agent, "select_label_evidence", None)
    excerpts = list(dict.fromkeys(
        clean_section(value, prefix)
        for name, prefix in (("uses", "uses?"), ("purpose", "purpose"), ("warnings", "warnings?"), ("inactive_ingredients", "inactive ingredients?"))
        for value in label.get(name, [])
        if value
    ))
    if select and excerpts:
        try:
            selected = await select(question, brand, excerpts, history)
        except AnalysisError:
            selected = []
        if selected:
            return f"The verified {brand} label says:\n" + "\n".join(f"• {sentence(excerpts[index])}" for index in selected)
    return f"I can answer questions about {brand} from its verified label. What would you like to know about its ingredients, uses, warnings, or recalls?"
