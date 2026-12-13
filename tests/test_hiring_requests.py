"""Exercise unseen hiring requests through the graph without a network provider."""
from uuid import uuid4

import pytest

from scout.graph import run_scout
from scout.nodes.validate_request import validate_request_node
from scout.state import ParsedIntent
from scout.tools import adzuna
from scout.utils.relevance import _title_score
from scout.utils.geography import scope


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Network access is forbidden in this suite")
    monkeypatch.setattr(adzuna, "_call_adzuna_api", unexpected)


@pytest.mark.parametrize("role,city,currency", [
    ("Product Manager", "Mumbai", "INR"),
    ("DevOps Engineer", "Pune", "INR"),
    ("Registered Nurse", "Seattle", "USD"),
    ("Marketing Coordinator", "London", "GBP"),
    ("UX Designer", "Hyderabad", "INR"),
    ("Financial Analyst", "Boston", "USD"),
])
def test_unseen_role(monkeypatch, role, city, currency):
    def listings(**query):
        return [dict(id=str(i), company=f"Employer {i}", title=title, location=place,
                     description="Required skills include Excel, SQL.",
                     redirect_url=f"https://example.org/{i}")
                for i, (title, place) in enumerate([
                    (role, city), ("Civil Engineer", city), (role, "Unrelated City")])]
    monkeypatch.setattr(adzuna, "_load_offline_fixture", listings)
    result = run_scout(f"{role}, {city}", thread_id=uuid4().hex)
    brief = result["market_brief"]
    assert not brief.run_notes.questions_asked
    assert brief.total_postings == 1 and brief.compensation.currency == currency
    assert brief.recommendations.suggested_salary_band is None
    assert brief.outlook_provisional and brief.run_notes.search_attempts == 3


@pytest.mark.parametrize("request_text,answers,role,city,currency", [
    ("any, anywhere", ["Product Owner", "Mumbai"], "Product Owner", "Mumbai", "INR"),
    ("Developer", ["Python Developer", "Pune"], "Python Developer", "Pune", "INR"),
    ("Manager, India", ["Product Manager", "Mumbai"], "Product Manager", "Mumbai", "INR"),
    ("Analyst, Texas", ["Data Analyst", "Bangalore"], "Data Analyst", "Bangalore", "INR"),
    ("Data Engineer, anywhere", ["Seattle"], "Data Engineer", "Seattle", "USD"),
    ("Engineer, Texas", ["Not sure.", "anywhere!"], "Software Engineer", "Texas", "USD"),
    ("Developer, unspecified", ["Python Developer"], "Python Developer", "Unspecified location", "USD"),
    ("any, any", ["anything", "I don't know"], "Unspecified role", "Unspecified location", "USD"),
])
def test_vague_resume(request_text, answers, role, city, currency):
    thread = uuid4().hex
    paused = run_scout(request_text, thread_id=thread)
    assert paused["http_requests_used"] == 0
    questions = paused["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3
    result = run_scout("", thread_id=thread, resume=answers)
    assert result["clarification_rounds"] == 1
    brief = result["market_brief"]
    assert brief.run_notes.questions_asked == questions
    assert (brief.role, brief.location.split(" (")[0], brief.compensation.currency) == (role, city, currency)
    if city == "Unspecified location":
        assert result["skip_reason"] and "No search ran" in brief.summary
        assert brief.run_notes.http_requests_used == brief.run_notes.search_attempts == 0


@pytest.mark.parametrize("phrase,field,answer,value", [
    ("remote but strictly onsite", "work_mode", "on-site", "onsite"),
    ("hybrid and remote", "work_mode", "remote", "remote"),
    ("full time and part-time", "employment_type", "part time", "part_time"),
])
def test_conflicts(phrase, field, answer, value):
    thread = uuid4().hex
    state = run_scout("Product Manager, Mumbai " + phrase, thread_id=thread)
    assert list(state["question_fields"].values()) == [field]
    result = run_scout("", thread_id=thread, resume=[answer])
    assert getattr(result["parsed_intent"], field) == value


def test_unresolved_conflict_does_not_dispatch():
    thread = uuid4().hex
    run_scout("Nurse, Seattle remote but onsite", thread_id=thread)
    result = run_scout("", thread_id=thread, resume=["not sure"])
    assert result["http_requests_used"] == 0 and "work mode" in result["skip_reason"]


@pytest.mark.parametrize("phrase", ["remote or hybrid", "remote, not onsite", "full-time / part-time"])
def test_choices_and_negations_are_not_conflicts(phrase):
    intent = ParsedIntent(role="Engineer Manager", location="Seattle", is_ambiguous=False)
    assert not validate_request_node(dict(parsed_intent=intent, raw_request=phrase))["pending_questions"]


@pytest.mark.parametrize("role,title,accepted", [
    ("Registered Nurse", "RN - ICU", True),
    ("Registered Nurse", "Registered Nurse Assistant", False),
    ("C++ Developer", "C# Developer", False),
    ("C++ Developer", "C Developer", False),
    ("HR Manager", "Human Resources Manager", True),
    ("QA Engineer", "Quality Assurance Engineer", True),
    ("Site Reliability Engineer", "SRE", True),
    ("UX Designer", "User Experience Designer", True),
    ("Software Engineer", "Senior SDE", True),
    ("DevOps Engineer", "Dev Ops Engineer", True),
])
def test_role_matches(role, title, accepted):
    assert _title_score(role, title)[1] is accepted


@pytest.mark.parametrize("target,actual,area", [
    ("Chennai", "Madras, Tamil Nadu", "local"),
    ("Mumbai", "Bombay, Maharashtra", "local"),
    ("Boston", "Cambridge, MA", "nearby"),
    ("Chicago", "Evanston, IL", "nearby"),
    ("Kolkata", "Calcutta", "local"),
    ("Boston", "Cambridge, United Kingdom", None),
])
def test_city_aliases(target, actual, area):
    assert scope(target, actual) == area


def test_nursing_skills_and_variants():
    from types import SimpleNamespace
    from scout.nodes.analyzer import _match_skills
    from scout.nodes.planner import _title_variants
    assert _title_variants("Registered Nurse", 0) == ["Registered Nurse", "RN"]
    advert = SimpleNamespace(id="1", title="RN",
                             description="Basic life support (BLS) and electronic health records")
    assert set(_match_skills([advert], [])["1"]) == {"BLS", "EHR"}


def test_marketing_and_finance_skill_terms():
    from types import SimpleNamespace
    from scout.nodes.analyzer import _match_skills
    advert = SimpleNamespace(id="2", title="Marketing Analyst",
                             description="Search engine optimisation, GA4 and financial modelling")
    assert set(_match_skills([advert], [])["2"]) == {"SEO", "GA4", "Financial Modeling"}


@pytest.mark.parametrize("text,preference,expected", [
    ("Data Engineer", "auto", "INR"),
    ("Data Engineer in USD", "auto", "USD"),
    ("Data Engineer", "GBP", "GBP"),
])
def test_currency_after_location_answer(text, preference, expected):
    state = dict(raw_request=text, preferences={"currency": preference},
                 parsed_intent=ParsedIntent(role="Data Engineer", location="", is_ambiguous=True,
                                            target_currency="GBP" if preference == "GBP" else "USD"),
                 clarification_rounds=1,
                 clarification_qa=[dict(field="location", answer="Pune")])
    assert validate_request_node(state)["parsed_intent"].target_currency == expected
