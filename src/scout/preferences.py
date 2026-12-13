"""Opt-in defaults for a single user's local desktop installation."""
import os
from pathlib import Path
import re
from typing import Literal

from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, ConfigDict, Field

DB = Path(os.getenv("LOCALAPPDATA", Path.home() / ".local/share")) / "TalentMarketScout" / "preferences.db"


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    location: str = Field(default="", max_length=100)
    currency: Literal["auto", "USD", "INR", "EUR", "GBP", "AUD", "SGD", "CAD", "CHF"] = "auto"
    work_mode: Literal["any", "onsite", "remote", "hybrid"] = "any"
    employment_type: Literal["any", "full_time", "part_time", "contract"] = "any"
    scope: Literal["local", "nearby", "region"] = "region"


def stored_preferences(action="read", values=None):
    if action != "save" and not DB.exists():
        return Preferences()
    DB.parent.mkdir(parents=True, exist_ok=True)
    with SqliteStore.from_conn_string(str(DB)) as store:
        store.setup()
        key = (("scout", "desktop"), "defaults")
        if action == "save":
            store.put(*key, Preferences.model_validate(values).model_dump())
        elif action == "clear":
            store.delete(*key)
        item = store.get(*key)
        return Preferences.model_validate(item.value if item else {})


def mentions_currency(request):
    return bool(re.search(
        r"\b(?:USD|INR|EUR|GBP|AUD|SGD|CAD|CHF|dollars?|rupees?|euros?|pounds?)\b|[$\u20b9\u20ac\u00a3]", request, re.I
    ))


def apply_defaults(intent, request, defaults):
    prefs = Preferences.model_validate(defaults or {})
    changes = {}
    if not intent.location and prefs.location:
        changes["location"] = prefs.location
    for field in ("employment_type", "work_mode"):
        if getattr(intent, field) == "any" and getattr(prefs, field) != "any":
            changes[field] = getattr(prefs, field)
    if prefs.currency != "auto" and not mentions_currency(request):
        changes["target_currency"] = prefs.currency
    return intent.model_copy(update=changes), [f"Applied preference for {k}: {v}" for k, v in changes.items()]
