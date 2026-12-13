
"""Deterministic validation and clarification routing for hiring requests."""

from __future__ import annotations

import re
from typing import Any

from scout.state import ParsedIntent, ScoutState
from scout.nodes.normalizer import COUNTRY_CURRENCY
from scout.nodes.planner import _country_from_location
from scout.preferences import mentions_currency
from scout.utils.geography import US_STATES, INDIA_STATES, clean


GENERIC_ROLES = {
    "engineer",
    "developer",
    "manager",
    "analyst", "architect", "specialist", "sales", "designer", "consultant", "associate", "technician", "lead",
}

BROAD_LOCATIONS = {
    "texas",
    "california",
    "new york",
    "india",
    "united states",
    "usa",
    "uk",
    "united kingdom",
    "remote",
}

VAGUE_ANSWERS = {
    "",
    "any",
    "anything",
    "either",
    "not sure",
    "unsure",
    "no preference",
    "doesn't matter",
    "does not matter",
    "whatever",
    "anywhere",
    "unknown",
    "not specified",
    "unspecified",
    "n/a",
    "not sure where",
    "i don't know",
    "any location",
    "any role",
    "any city",
    "open to anything",
}

DEFAULT_ROLE = "Software Engineer"


def _conflicts(request: str):
    """Only flag distinct positive constraints, ignoring negations and alternatives."""
    text = re.sub(r"\b(?:not|no|without|non)[ -]+(?:remote|hybrid|on[ -]?site|full[ -]?time|part[ -]?time)\b",
                  "", request.lower())
    for field, pattern, question in (
        ("work_mode", r"\b(?:remote|hybrid|on[ -]?site)\b",
         "Which work mode is required (remote, hybrid or onsite)?"),
        ("employment_type", r"\b(?:full[ -]?time|part[ -]?time)\b",
         "Which employment type is required (full-time or part-time)?"),
    ):
        matches = list(re.finditer(pattern, text))
        if len({re.sub(r"[ -]", "", m[0]) for m in matches}) > 1:
            if not re.search(r"\bor\b|/", text[matches[0].end():matches[-1].start()]):
                yield field, question


def _normalize(value: str | None) -> str:
    """Normalize text for deterministic comparisons."""
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _vague(value: str) -> bool:
    return _normalize(value).rstrip(" .?!") in VAGUE_ANSWERS


def _is_generic_role(role: str) -> bool:
    """Return True when the role does not identify a professional domain."""
    normalized = re.sub(r"^(?:senior|junior|sr\.?|jr\.?|staff|principal|lead) ", "", _normalize(role))
    return not normalized or normalized in GENERIC_ROLES or normalized == "unknown"


def _is_broad_location(location: str) -> bool:
    """Return True when the location lacks a sufficiently precise scope."""
    normalized = _normalize(location)

    if not normalized or normalized == "unknown" or normalized in BROAD_LOCATIONS | US_STATES | INDIA_STATES:
        return True

    # A broad region followed by a country/state descriptor is still broad.
    broad_patterns = (
        r"^(all of )?texas(, usa)?$",
        r"^(all of )?california(, usa)?$",
        r"^(all of )?india$",
        r"^(anywhere in )?(the )?united states$",
        r"^(anywhere in )?the uk$",
    )
    return any(re.match(pattern, normalized) for pattern in broad_patterns)


def _apply_clarification_answers(
    intent: ParsedIntent,
    clarification_qa: list[dict[str, str]],
) -> ParsedIntent:
    """
    Apply explicit clarification answers to the relevant intent fields.

    Vague answers are deliberately not applied here. The default-resolution
    stage handles them after the single clarification round.
    """
    updates: dict[str, Any] = {}

    for item in clarification_qa:
        question = _normalize(item.get("question"))
        answer = (item.get("answer") or "").strip()

        if _vague(answer):
            continue

        field = item.get("field")
        if field == "role" or (not field and any(
            term in question
            for term in ("discipline", "specialization", "type of engineer", "role")
        )):
            # Preserve the user's answer while making a generic title usable.
            if field == "role" or _is_generic_role(intent.role):
                updates["role"] = answer

        elif field == "location" or any(
            term in question
            for term in ("city", "region", "location", "where")
        ):
            if _normalize(answer) not in {"entire region", "whole state", "statewide", "entire state", "countrywide"}:
                updates["location"] = answer

        elif "seniority" in question or "experience level" in question:
            updates["seniority"] = answer

        elif field == "work_mode" or "work mode" in question or "remote, hybrid" in question:
            normalized_answer = re.sub(r"on[ -]site", "onsite", _normalize(answer))
            if normalized_answer in {"remote", "hybrid", "onsite", "any"}:
                updates["work_mode"] = normalized_answer

        elif field == "employment_type" or "employment type" in question or "contract type" in question:
            normalized_answer = _normalize(answer).replace("-", "_").replace(" ", "_")
            if normalized_answer in {
                "full_time",
                "contract",
                "part_time",
                "any",
            }:
                updates["employment_type"] = normalized_answer

    return intent.model_copy(update=updates) if updates else intent


def validate_request_node(state: ScoutState) -> dict:
    """
    Apply deterministic ambiguity rules and resolve defaults after one
    clarification round.

    The graph should route back through this node after clarify_node resumes.
    """
    intent = state.get("parsed_intent")

    if intent is None:
        raise ValueError("parsed_intent is required before request validation.")

    clarification_rounds = state.get("clarification_rounds", 0)
    clarification_qa = state.get("clarification_qa", [])
    assumptions: list[str] = []

    # Apply any valid human answers before checking for remaining ambiguity.
    intent = _apply_clarification_answers(intent, clarification_qa)
    # Small models sometimes emit "any" in a required field.
    intent = intent.model_copy(update={
        name: "" for name in ("role", "location") if _vague(getattr(intent, name))
    })

    ambiguous_role = _is_generic_role(intent.role)
    broad_location = _is_broad_location(intent.location)

    questions: list[str] = []

    if ambiguous_role:
        questions.append(
            "Which engineering or professional discipline do you mean "
            "(for example, Software Engineer, Data Engineer, or Civil Engineer)?"
            if _normalize(intent.role) == "engineer"
            else "Which role are you hiring for?" if not intent.role
            else f"What specific domain or specialization do you mean by '{intent.role}'?"
        )

    if broad_location:
        questions.append(
            f"Which city or region in {intent.location} should the search focus on, "
            "or should it cover the entire region?" if intent.location else "Which city or region should we search?"
        )

    fields = [name for name, needed in (("role", ambiguous_role), ("location", broad_location)) if needed]
    conflicts = list(_conflicts(state.get("raw_request", "")))
    for field, question in conflicts:
        if len(fields) < 3:
            fields.append(field)
            questions.append(question)
    if intent.is_ambiguous and not clarification_rounds:
        for suggestion in intent.clarifying_questions:
            question = suggestion.strip()
            if not question or len(question) > 240 or len(questions) >= 3:
                continue
            # Never turn missing optional preferences into a required pause.
            field = None
            if re.search(r"\b(city|state|region|where|country|location|area|geography)\b", question, re.I):
                field = "location"
            elif re.search(r"\b(role|domain|discipline|speciali[sz]ation|job title|profession|type of|kind of)\b", question, re.I):
                field = "role"
            if field and field not in fields and question not in questions:
                fields.append(field)
                questions.append(question)

    # First pass: ask targeted questions and pause for human input.
    if questions and clarification_rounds < 1:
        updated_intent = intent.model_copy(
            update={
                "is_ambiguous": True,
                "ambiguity_reason": (
                    "The role, location or hiring constraints need clarification."
                ),
                "clarifying_questions": questions[:3],
            }
        )

        return {
            "parsed_intent": updated_intent,
            "pending_questions": questions[:3],
            "question_fields": dict(zip(questions, fields)),
        }

    # The single clarification round has been used. Resolve anything still vague.
    if clarification_rounds >= 1:
        missing = []
        if not intent.role:
            missing.append("role")
        if clean(intent.location) in {"remote", ""}:
            missing.append("location")
        for field, _ in conflicts:
            answer = next((a["answer"] for a in clarification_qa if a.get("field") == field), "")
            value = _normalize(answer).replace("-", " ")
            allowed = ({"remote", "onsite", "on site", "hybrid", "any"} if field == "work_mode"
                       else {"part time", "full time", "any"})
            if value not in allowed:
                missing.append(field.replace("_", " "))
            elif value == "any":
                intent = intent.model_copy(update={field: "any"})
        if missing:
            reason = "No search ran. Start a new request with a clear " + " and ".join(missing) + "."
            return {
                "parsed_intent": intent.model_copy(update={
                    "role": intent.role or "Unspecified role",
                    "location": intent.location or "Unspecified location",
                    "is_ambiguous": False, "clarifying_questions": [],
                }),
                "pending_questions": [], "skip_reason": reason, "assumptions": [reason],
            }
        if ambiguous_role:
            original_role = intent.role
            default_role = {"manager": "Project Manager", "analyst": "Data Analyst",
                            "developer": "Software Developer", "engineer": DEFAULT_ROLE,
                            "": DEFAULT_ROLE, "unknown": DEFAULT_ROLE}.get(_normalize(original_role), original_role)
            intent = intent.model_copy(update={"role": default_role})
            assumptions.append(
                f"Role '{original_role}' remained ambiguous after clarification; "
                f"defaulted to '{default_role}'." if default_role != original_role
                else f"Retained broad role '{original_role}' because clarification was inconclusive."
            )

        if broad_location:
            original_location = intent.location
            intent = intent.model_copy(
                update={"location": f"{original_location} (statewide/region-wide)"}
            )
            assumptions.append(
                f"The search covers the entire stated region of {original_location}."
            )

    prefs = state.get("preferences") or {}
    if (intent.location != state["parsed_intent"].location
            and prefs.get("currency", "auto") == "auto"
            and not mentions_currency(state.get("raw_request", ""))):
        currency = COUNTRY_CURRENCY.get(_country_from_location(intent.location))
        if currency and currency != intent.target_currency:
            intent = intent.model_copy(update={"target_currency": currency})
            assumptions.append(f"Reporting pay in {currency} for the clarified location.")

    updated_intent = intent.model_copy(
        update={
            "is_ambiguous": False,
            "ambiguity_reason": None,
            "clarifying_questions": [],
        }
    )

    return {
        "parsed_intent": updated_intent,
        "pending_questions": [],
        "assumptions": assumptions,
    }


def route_after_validation(state: ScoutState) -> str:
    """Route ambiguous first-pass requests to HITL clarification."""
    if state.get("skip_reason"):
        return "empty_evidence"
    intent = state.get("parsed_intent")

    if (
        intent is not None
        and intent.is_ambiguous
        and state.get("clarification_rounds", 0) < 1
    ):
        return "clarify_node"

    return "plan_search_node"
