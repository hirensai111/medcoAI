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
