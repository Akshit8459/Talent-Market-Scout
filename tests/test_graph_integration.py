from uuid import uuid4

import pytest

from scout.graph import graph, run_scout
from scout.nodes import planner
from scout.tools import adzuna


def test_clear_checkpoint_and_sparse_retry():
    thread = uuid4().hex
    result = run_scout("Data Analyst, Bangalore", thread_id=thread)
    assert result["clarification_qa"] == []
    assert result["broadening_attempt"] == 2
    assert result["search_exhausted"]
    saved = graph.get_state({"configurable": {"thread_id": thread}})
    assert not saved.next
    assert saved.values["market_brief"] == result["market_brief"]
    assert 0 < result["market_brief"].total_postings < 15


@pytest.mark.parametrize("answers,role", [
    (["Backend Engineer", "Austin"], "Backend Engineer"),
    (["any", "any"], "Software Engineer"),
    (["Civil Engineer"], "Civil Engineer"),
    (123, "Software Engineer"),
])
def test_resume_and_replay(answers, role):
    thread = uuid4().hex
    paused = run_scout("Engineer, Texas", thread_id=thread)
    questions = paused["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3
    result = run_scout("", thread_id=thread, resume=answers)
    brief = result["market_brief"]
    assert brief.role == role
    assert brief.run_notes.questions_asked == questions
    if role == "Backend Engineer":
        assert brief.location == "Austin"
        assert all("Backend" in p.title for p in result["deduped_postings"])
    with pytest.raises(ValueError, match="no pending"):
        run_scout("", thread_id=thread, resume=answers)


def test_unknown_thread():
    with pytest.raises(ValueError, match="no pending"):
        run_scout("", thread_id=uuid4().hex, resume="Austin")


def test_empty_market(monkeypatch):
    monkeypatch.setattr(adzuna, "_load_offline_fixture", lambda **kwargs: [])
    result = run_scout("Data Analyst, Bangalore", thread_id=uuid4().hex)
    brief = result["market_brief"]
    assert brief.total_postings == 0 and not brief.insights
    assert brief.run_notes.search_attempts == 3 and brief.run_notes.search_exhausted
    assert brief.recommendations.suggested_salary_band is None


def test_approval_edits_and_large_parallel_graph(monkeypatch):
    monkeypatch.setattr(planner, "ENABLE_PLAN_APPROVAL", True)
    load = adzuna._load_offline_fixture
    monkeypatch.setattr(adzuna, "_load_offline_fixture", lambda **kwargs: [
        row for page in range(1, 6) for row in load("large", "Bangalore", "in", page)
    ])
    thread = uuid4().hex
    paused = run_scout("Data Analyst, Bangalore", thread_id=thread)
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"
    assert paused["http_requests_used"] == 0
    result = run_scout("", thread_id=thread, resume={"approved": True, "edits": {"days_back": 12}})
    assert result["search_plan"].days_back == 12
    batches = result["batch_results"]
    assert sorted(len(b.analyzed_posting_ids) for b in batches) == [10] + [40] * 6
    assert len({i for b in batches for i in b.analyzed_posting_ids}) == 250
    assert result["market_brief"].total_postings == 250
    assert result["market_brief"].top_skills
    assert not result["search_exhausted"]


def test_search_failure_stops_without_repeated_api_calls(monkeypatch):
    from scout import config
    from scout.offline import FixtureModel
    import scout.nodes.intake as intake
    import scout.nodes.fetcher as fetcher

    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "test")
    def fail(**kwargs):
        raise adzuna.AuthError("Mock authentication failed")
    monkeypatch.setattr(adzuna, "_call_adzuna_api", fail)
    for module in (intake, planner, fetcher):
        monkeypatch.setattr(module, "get_llm", FixtureModel)
    result = run_scout("Data Analyst, Bangalore", thread_id=uuid4().hex)
    assert result["http_requests_used"] == result["broadening_attempt"] == 0
    assert result["api_error"] and result["market_brief"].run_notes.limitations
