"""Resilient Adzuna job search tool with two-level HTTP budget governance and offline fixtures."""

import hashlib
import json
import os
import threading
import time
from copy import deepcopy
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any

import httpx
from langchain_core.tools import tool
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from langgraph.prebuilt import InjectedState

from scout import config


class RateLimitError(Exception):
    """Raised on HTTP 429 to trigger tenacity exponential backoff."""


class AuthError(Exception):
    """Raised on HTTP 401/403 for fast-fail credential diagnostics."""


class BudgetExhaustedError(Exception):
    """Raised when thread-scoped HTTP request budget is exhausted."""


_BUDGET_LOCK = threading.Lock()
_THREAD_BUDGET: dict[str, int] = {}


def get_http_requests_used(thread_id: str) -> int:
    """Return the number of HTTP requests consumed by a thread."""
    with _BUDGET_LOCK:
        return _THREAD_BUDGET.get(thread_id, 0)


def reset_http_budget(thread_id: str) -> None:
    """Reset the HTTP request counter for a thread (used in tests/new runs)."""
    with _BUDGET_LOCK:
        _THREAD_BUDGET[thread_id] = 0


def _consume_budget(thread_id: str, *, live_adzuna: bool = False) -> int:
    """Atomically check and increment the thread-scoped HTTP budget."""
    with _BUDGET_LOCK:
        used = _THREAD_BUDGET.get(thread_id, 0)
        if used >= config.MAX_HTTP_REQUESTS:
            raise BudgetExhaustedError(
                f"HTTP budget exhausted ({used}/{config.MAX_HTTP_REQUESTS})"
            )
        if live_adzuna:
            _reserve_live_attempt()
        _THREAD_BUDGET[thread_id] = used + 1
        return used + 1


def _load_offline_fixture(what: str, where: str, country: str, page: int) -> list[dict[str, Any]]:
    """Load deterministic synthetic postings from fixtures/ when OFFLINE_MODE=true."""
    fixtures_dir: Path = config.FIXTURES_DIR
    query_text = f"{what} {where} {country}".lower()

    if "250" in query_text or "large" in query_text:
        fixture_file = fixtures_dir / "large_250_postings.json"
    elif "bangalore" in query_text or "bengaluru" in query_text or country.lower() == "in":
        fixture_file = fixtures_dir / "clear_bangalore.json"
    else:
        fixture_file = fixtures_dir / "ambiguous_texas.json"

    if not fixture_file.exists():
        return []

    with fixture_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    postings = data.get("results", data) if isinstance(data, dict) else data
    page_size = 50
    start = max(0, (page - 1) * page_size)
    return postings[start : start + page_size]


_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _quota_folder():
    fingerprint = hashlib.sha256(config.ADZUNA_APP_KEY.encode()).hexdigest()
    root = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local/share")
    return root / "TalentMarketScout" / "quota" / fingerprint


def remaining_local_calls():
    """Local reservations only. The provider balance may differ."""
    limit = os.getenv("ADZUNA_TOTAL_LIMIT", "").strip()
    if not limit:
        return None
    if not limit.isdecimal() or len(limit) > 6:
        return 0
    try:
        return max(0, int(limit) - sum(1 for path in _quota_folder().glob("*")
                                      if path.name.isdecimal() and int(path.name) < int(limit)))
    except OSError:
        return None


def _reserve_live_attempt():
    """Optional cumulative per-key ceiling across processes, runs and retries."""
    limit = os.getenv("ADZUNA_TOTAL_LIMIT", "").strip()
    if not limit:
        return
    if not limit.isdecimal() or len(limit) > 6:
        raise BudgetExhaustedError("Invalid ADZUNA_TOTAL_LIMIT. No request sent.")
    folder = _quota_folder()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for slot in range(int(limit)):
            try:
                (folder / str(slot)).touch(exist_ok=False)
                return
            except FileExistsError:
                continue
    except OSError:
        raise BudgetExhaustedError("Unable to reserve a live request.") from None
    raise BudgetExhaustedError("Cumulative Adzuna limit reached. No request sent.")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.TimeoutException, RateLimitError)),
    reraise=True,
)
def _call_adzuna_api(
    what: str,
    where: str,
    country: str,
    page: int,
    days_back: int,
    thread_id: str,
) -> tuple[list[dict[str, Any]], int]:
    """Execute a single Adzuna REST API request with tenacity retry and budget tracking."""
    url = f"https://api.adzuna.com/v1/api/jobs/{country.lower()}/search/{page}"
    params = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "what": what,
        "where": where,
        "max_days_old": days_back,
        "results_per_page": 50,
    }
    headers = {"Accept": "application/json"}

    with httpx.Client(timeout=15.0) as client:
        used = _consume_budget(thread_id, live_adzuna=True)
        resp = client.get(url, params=params, headers=headers)

    if resp.status_code == 429:
        raise RateLimitError("Adzuna API rate limit (HTTP 429)")
    if resp.status_code in (401, 403):
        raise AuthError(
            f"Adzuna authentication failed (HTTP {resp.status_code}). "
            "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
        )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("Malformed job search response")
    return payload["results"], used


@tool
def search_jobs(
    what: str,
    where: str,
    country: str = "us",
    page: int = 1,
    days_back: int = 30,
    thread_id: Annotated[str, InjectedState("thread_id")] = "default",
) -> dict[str, Any]:
    """Search Adzuna for job postings matching role, location, and recency.

    Enforces the thread-scoped MAX_HTTP_REQUESTS=8 budget and supports OFFLINE_MODE=true.
    """
    if get_http_requests_used(thread_id) >= config.MAX_HTTP_REQUESTS:
        return {
            "status": "budget_exhausted",
            "postings": [],
            "http_requests_used": get_http_requests_used(thread_id),
            "error": f"HTTP request budget ({config.MAX_HTTP_REQUESTS}) exhausted.",
        }

    if config.OFFLINE_MODE:
        try:
            used = _consume_budget(thread_id)
        except BudgetExhaustedError as exc:
            return {
                "status": "budget_exhausted",
                "postings": [],
                "http_requests_used": get_http_requests_used(thread_id),
                "error": str(exc),
            }
        postings = _load_offline_fixture(what=what, where=where, country=country, page=page)
        return {
            "status": "ok",
            "postings": postings,
            "http_requests_used": used,
        }

    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        return {
            "status": "error",
            "postings": [],
            "http_requests_used": get_http_requests_used(thread_id),
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY.",
        }

    ttl = os.getenv("ADZUNA_CACHE_SECONDS", "900").strip()
    ttl = min(int(ttl), 3600) if ttl.isdecimal() and len(ttl) <= 6 else 0
    key = (_quota_folder().name, config.ADZUNA_APP_ID, what, where, country, page, days_back)
    if ttl:
        with _CACHE_LOCK:
            hit = _CACHE.get(key)
            if hit and time.monotonic() - hit[0] < ttl:
                _CACHE.move_to_end(key)
                return {"status": "ok", "postings": deepcopy(hit[1]),
                        "http_requests_used": get_http_requests_used(thread_id),
                        "cached": True, "age_seconds": int(time.monotonic() - hit[0])}
    try:
        postings, used = _call_adzuna_api(
            what=what,
            where=where,
            country=country,
            page=page,
            days_back=days_back,
            thread_id=thread_id,
        )
        if ttl and postings:
            with _CACHE_LOCK:
                _CACHE[key] = (time.monotonic(), deepcopy(postings))
                _CACHE.move_to_end(key)
                while len(_CACHE) > 64:
                    _CACHE.popitem(last=False)
        return {
            "status": "ok",
            "postings": postings,
            "http_requests_used": used,
        }
    except BudgetExhaustedError as exc:
        return {
            "status": "budget_exhausted",
            "postings": [],
            "http_requests_used": get_http_requests_used(thread_id),
            "error": str(exc),
        }
    except AuthError as exc:
        return {
            "status": "error",
            "postings": [],
            "http_requests_used": get_http_requests_used(thread_id),
            "error": str(exc),
        }
    except (httpx.HTTPError, RateLimitError, RetryError, ValueError) as exc:
        return {
            "status": "error",
            "postings": [],
            "http_requests_used": get_http_requests_used(thread_id),
            "error": f"Adzuna API request failed ({type(exc).__name__})",
        }
