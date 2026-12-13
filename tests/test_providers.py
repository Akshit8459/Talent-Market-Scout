from datetime import datetime, timezone
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage, ToolMessage
import pytest

from scout import config
from scout.graph import collect_search_results_node, run_scout
from scout.state import ParsedIntent, SearchPlan
from scout.tools import addons
from scout.tools.adzuna import get_http_requests_used


@pytest.fixture
def plan():
    return SearchPlan(title_variants=["Software Engineer"], location_query="Bangalore", country_code="in")


def test_missing_credentials_prevent_live_run(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "")
    with pytest.raises(ValueError, match="Adzuna"):
        run_scout("Data Analyst, Bangalore", thread_id=uuid4().hex)


def test_addons_require_success_and_share_budget(plan, monkeypatch):
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADDONS", {"greenhouse", "jobicy", "himalayas"})
    monkeypatch.setattr(config, "GREENHOUSE_BOARDS", ("example",))
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        assert "app_key" not in kwargs["params"] and "app_id" not in kwargs["params"]
        return httpx.Response(200, json={"jobs": []}, request=httpx.Request("GET", url))
    monkeypatch.setattr(addons.httpx, "get", get)
    thread = uuid4().hex
    state = dict(thread_id=thread, search_plan=plan,
                 parsed_intent=ParsedIntent(role="Software Engineer", location="Bangalore", is_ambiguous=False),
                 messages=[AIMessage(content="", tool_calls=[dict(id="a", name="search_jobs", args={})]),
                           ToolMessage(content='{"status":"error","error":"failed"}', tool_call_id="a")])
    assert collect_search_results_node(state)["api_error"] == "failed"
    assert not calls
    state["messages"][-1] = ToolMessage(content='{"status":"ok","postings":[]}', tool_call_id="a")
    result = collect_search_results_node(state)
    assert len(calls) == get_http_requests_used(thread) == 1
    assert result["addons_checked"] and result["http_requests_used"] == 1
    collect_search_results_node({**state, **result})
    assert len(calls) == 1


@pytest.mark.parametrize("source", ["jobicy", "himalayas", "greenhouse:stripe"])
def test_maps_current_postings_and_filters_expired(plan, monkeypatch, source):
    now = datetime.now(timezone.utc)
    url = "https://example.com/jobs/42"
    item = dict(id=42, companyName="Example", company_name="Example", jobTitle="Software Engineer",
                title="Software Engineer", jobGeo="India", location={"name":"Bengaluru"},
                pubDate=now.isoformat(), first_published=now.isoformat(), url=url, guid=url,
                absolute_url=url, locationRestrictions=["India"], content="<p>Python</p>",
                jobDescription="Python", description="Python")
    old = dict(item, expiryDate=1000, application_deadline=1000)
    def get(url, **kwargs):
        return httpx.Response(200, json={"jobs":[item, old]}, request=httpx.Request("GET", url))
    monkeypatch.setattr(addons.httpx, "get", get)
    rows = addons.fetch(source, plan, uuid4().hex)
    assert len(rows) == 1
    assert rows[0]["source"] == source and rows[0]["redirect_url"] == url
    assert rows[0]["description"] == "Python"


def test_remote_feeds_are_opt_in():
    assert not list(addons.feeds({"jobicy", "himalayas"}, False))
    assert set(addons.feeds({"jobicy", "himalayas"}, True)) == {"himalayas", "jobicy"}
    assert list(addons.feeds(set(), True)) == []
