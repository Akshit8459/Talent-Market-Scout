"""Optional public job feeds. Live graph use requires Adzuna success first."""

from datetime import datetime, timedelta, timezone
from html import unescape
import re

import httpx

from scout import config
from scout.tools.adzuna import _consume_budget, BudgetExhaustedError, get_http_requests_used


def _date(value):
    if not value:
        return None
    if str(value).isdigit():
        return datetime.fromtimestamp(int(value), timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _text(value):
    return " ".join(unescape(re.sub("<[^>]+>", " ", str(value or ""))).split())


def _map(source, job):
    if source.startswith("greenhouse:"):
        company = job.get("company_name") or source.split(":")[1]
        location = job["location"]["name"]
        title, url = job["title"], job["absolute_url"]
        published, expiry = job.get("first_published"), job.get("application_deadline")
        description = _text(unescape(job.get("content") or ""))
        employment = ""
    elif source == "jobicy":
        company, location = job["companyName"], job["jobGeo"]
        title, url = job["jobTitle"], job["url"]
        published, expiry = job["pubDate"], job.get("expiryDate")
        description = _text(job.get("jobDescription") or job.get("jobExcerpt"))
        employment = (job.get("jobType") or [""])[0]
    else:
        company = job["companyName"]
        location = ", ".join(job.get("locationRestrictions") or ["Worldwide"])
        title, url = job["title"], job["guid"]
        published, expiry = job["pubDate"], job.get("expiryDate")
        description = _text(job.get("description") or job.get("excerpt"))
        employment = job.get("employmentType") or ""
    if not published or not url.startswith("https://"):
        return None
    row = dict(id=f"{source}:{job.get('id') or url}", title=_text(title),
               company=_text(company), location=_text(location), source=source,
               description=description[:6000], redirect_url=url,
               created_at=_date(published).isoformat(), employment_type=employment,
               expires=_date(expiry))
    if source in {"jobicy", "himalayas"}:
        row["work_mode"] = "remote"
    if source == "himalayas" and job.get("currency") and job.get("salaryPeriod"):
        row.update(salary_min=job.get("minSalary"), salary_max=job.get("maxSalary"),
                   salary_period=job["salaryPeriod"], salary_currency=job["currency"])
    return row


def feeds(names, remote):
    if "greenhouse" in names:
        for board in config.GREENHOUSE_BOARDS:
            if re.fullmatch(r"[A-Za-z0-9_-]+", board):
                yield "greenhouse:" + board
    if remote:
        yield from sorted(names & {"himalayas", "jobicy"})


def fetch(source, plan, thread_id):
    """Fetch one page with its own public parameters and shared request accounting."""
    country = plan.country_code.lower()
    title = plan.title_variants[0]
    if source.startswith("greenhouse:"):
        board = source.split(":", 1)[1]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", board):
            raise ValueError("Invalid board token")
        url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs"
        params = {"content": "true"}
    elif source == "jobicy":
        url = "https://jobicy.com/api/jobs"
        params = {"count": 50, "geo": {"us": "usa", "in": "india"}[country], "tag": title}
    elif source == "himalayas":
        url = "https://himalayas.app/jobs/api/search"
        params = {"country": country, "q": title, "sort": "recent"}
    else:
        raise ValueError("Unknown job feed")
    _consume_budget(thread_id)
    response = httpx.get(url, params=params, timeout=25)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
        raise ValueError("No jobs array")
    now = datetime.now(timezone.utc)
    accepted = []
    for item in payload["jobs"]:
        try:
            row = _map(source, item)
            if not row:
                continue
            expiry = row.pop("expires")
            if expiry and expiry < now:
                continue
            if not now - timedelta(days=plan.days_back) <= _date(row["created_at"]) <= now:
                continue
            if source.startswith("greenhouse:"):
                city = plan.location_query.split(",")[0].strip().casefold().replace("bengaluru", "bangalore")
                location = row["location"].casefold().replace("bengaluru", "bangalore")
                if not city or city not in location:
                    continue
                if not any(set(re.findall(r"\w+", variant.lower())) <=
                           set(re.findall(r"\w+", row["title"].lower())) for variant in plan.title_variants):
                    continue
            accepted.append(row)
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError, OSError):
            continue
    return accepted[:50]


def supplement(state, updates):
    """Run once, only after the primary tool returned a successful response."""
    if config.OFFLINE_MODE or not config.ADDONS or state.get("addons_checked"):
        return
    updates["addons_checked"] = True
    plan = state["search_plan"]
    remote = state["parsed_intent"].work_mode == "remote"
    notes = updates.setdefault("assumptions", [])
    for source in feeds(config.ADDONS, remote):
        try:
            rows = fetch(source, plan, state["thread_id"])
            updates["raw_postings"].extend(rows)
            if updates.get("search_history"):
                updates["search_history"][-1].setdefault("supplemental", {})[source] = len(rows)
            notes.append(f"{source} supplied {len(rows)} candidates before relevance checks.")
        except BudgetExhaustedError:
            notes.append("No further add-on requests available.")
            break
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            notes.append(f"{source} unavailable ({type(exc).__name__}).")
    updates["http_requests_used"] = max(updates["http_requests_used"],
                                        get_http_requests_used(state["thread_id"]))
