from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from scout import config, preferences
from scout.graph import run_scout
from scout.nodes import aggregator, analyzer, brief_generator, intake, planner
from scout.nodes.clarify import validate_answers
from scout.nodes.evidence_gate import validate_evidence_node, route_after_evidence
from scout.nodes.interpretation import interpret, outlook, Reading
from scout.nodes.normalizer import normalize_filter_dedupe_node
from scout.nodes.validate_request import validate_request_node
from scout.state import ParsedIntent, BatchInput, MarketBrief
from scout.utils.geography import scope, country
from scout.utils.renderer import render_brief_markdown
from scout.utils.salary import normalize_salary


def intent(**options):
    return ParsedIntent(**dict(dict(role="Backend Engineer", location="Austin",
                                    is_ambiguous=False), **options))


def row(i=1, **options):
    return dict(dict(id=str(i), title="Backend Engineer", location="Austin, TX", company=f"Acme {i}",
                     description="Required skills include PostgreSQL, Docker, Python. Experience required.",
                     employment_type="full_time", work_mode="onsite", salary_min=80000, salary_max=100000,
                     salary_currency="USD", redirect_url=f"https://example.org/{i}"), **options)


def normalize(rows, **kwargs):
    state = dict(raw_postings=rows, parsed_intent=intent(**kwargs))
    return {**state, **normalize_filter_dedupe_node(state)}


@pytest.mark.parametrize("target,actual,work,expected", [
    ("Austin", "Seattle, WA, United States", "remote", None),
    ("Austin", "Austin, Canada", "remote", None),
    ("Bangalore", "India, United States", "remote", "local"),
    ("Austin", "Seattle", "onsite", None), ("Austin", "Seattle, WA", "remote", None),
    ("Austin", "United States", "remote", "local"), ("Austin", "India", "remote", None),
    ("Austin", "Worldwide", "remote", "local"), ("Austin", "Round Rock, TX", "hybrid", "nearby"),
    ("Austin, TX", "Dallas, Texas", "onsite", "region"), ("Texas", "Austin", "onsite", "local"),
    ("India", "Bengaluru", "onsite", "local"), ("Bangalore", "Bengaluru, Karnataka", "onsite", "local"),
    ("Mumbai", "Navi Mumbai", "onsite", "nearby"), ("San Francisco", "Austin", "remote", None),
])
def test_scope(target, actual, work, expected):
    assert scope(target, actual, work == "remote") == expected


@pytest.mark.parametrize("mode,location,work,employment,accepted", [
    ("remote","Seattle","onsite","full_time",False), ("remote","Austin","hybrid","full_time",False),
    ("remote","United States","remote","full_time",True), ("remote","India","remote","full_time",False),
    ("hybrid","Austin","onsite","full_time",False), ("hybrid","Austin","hybrid","contract",False),
    ("onsite","Austin","onsite","full_time",True), ("onsite","Dallas, TX","onsite","full_time",False),
])
def test_explicit_constraints(mode, location, work, employment, accepted):
    state = normalize([row(work_mode=work, location=location, employment_type=employment)],
                      work_mode=mode, employment_type="full_time")
    assert bool(state["deduped_postings"]) == accepted


@pytest.mark.parametrize("role,place", [("Designer","Florida"), ("Consultant","India"),
    ("Architect","California"), ("Specialist","Mumbai"), ("Senior Engineer","USA"),
    ("Sales","Remote"), ("Manager","New York")])
def test_unseen_ambiguities(role, place):
    result = validate_request_node({"parsed_intent": intent(role=role, location=place)})
    assert 1 <= len(result["pending_questions"]) <= 3
    assert "role" in result["question_fields"].values()


def test_model_question_and_answer():
    i = intent(role="Partner", is_ambiguous=True, clarifying_questions=[
        "What type of partner?", "Which domain?", "What is your salary?", "Where is the role?"][:3])
    assert validate_request_node({"parsed_intent": i})["question_fields"] == {"What type of partner?":"role"}
    answers = [{"field":"role", "question":"What type of partner?", "answer":"HR Business Partner"},
               {"question":"What seniority?", "answer":"Senior"},
               {"question":"Work mode?", "answer":"Hybrid"},
               {"question":"Employment type?", "answer":"Part-time"}]
    result = validate_request_node(dict(parsed_intent=i, clarification_qa=answers, clarification_rounds=1))
    result = result["parsed_intent"]
    assert (result.role, result.seniority, result.work_mode, result.employment_type) == (
        "HR Business Partner", "Senior", "hybrid", "part_time")


def test_bad_payloads():
    for data in ["one", {"answers": [None, {"question":"A","answer":"OK"}, {}]},
                 {"answers": {1: "bad","A":None}}, {"answers":0}, [[],1,2]]:
        assert validate_answers(data, ["A", "B"])[1]
    with pytest.raises(ValueError):
        validate_request_node({})


def test_regional_counts_and_full_disclosure():
    rows = [row(1, employment_type="contract"), row(2, salary_min=50000, salary_max=None),
            row(3, salary_is_predicted=True), row(4), row(5,location="Round Rock"),
            row(6,location="Dallas, TX"), row(7, company="Acme 4", source="jobicy")]
    s = normalize(rows)
    assert len(s["deduped_postings"]) == 4
    assert s["source_counts"]["jobicy"] == dict(retrieved=1, parsed=1, relevant=1, unique=0)
    s.update(analyzer.analyze_batch_node(analyzer.fan_out_batches(s)[0].arg))
    s.update(aggregator.aggregate_evidence_node(s))
    b = brief_generator.generate_brief_node(s)["market_brief"]
    assert b.compensation.disclosure_pct == 75 and b.compensation.usable_full_time_pct == 25
    assert b.compensation.midpoint_distribution.median == 90000
    assert len(b.sources) == 4
    assert {k:len(v) for k,v in b.run_notes.comparison_sources.items()} == {"nearby":1,"region":1}
    md = render_brief_markdown(b)
    assert "Separate region comparison" in md and "Annual midpoint quartiles" in md
    assert "Source coverage" in md and "Insufficient evidence" in md


def test_contract_only():
    s=normalize([row(employment_type="contract")])
    s.update(analyzer.analyze_batch_node(analyzer.fan_out_batches(s)[0].arg))
    s.update(aggregator.aggregate_evidence_node(s))
    b=brief_generator.generate_brief_node(s)["market_brief"]
    assert b.compensation.disclosure_pct == 100
    assert not b.compensation.usable_full_time_count and not b.recommendations.suggested_salary_band


@pytest.mark.parametrize("args", [dict(minimum=0), dict(minimum=200000), dict(currency="XXX"),
    dict(target_currency="XXX"), dict(fx_rates={"USD":0}), dict(maximum=float("inf")),
    dict(maximum=90000000)])
def test_bad_ranges(args):
    params = dict(posting_id="1", minimum=55000, maximum=75000, currency="USD",
                  target_currency="USD", period="annual")
    assert normalize_salary(**{**params,**args}).excluded_reason


def test_bad_rows_and_modes():
    s = normalize([None, {}, row(0,work_mode="",description="Not remote", created="bad"),
                   row(1,work_mode="",description="Hybrid, occasional remote work"),
                   row(2, work_mode="",description="Work from home", salary_currency=""),
                   row(3, work_mode="",employment_type="",created="2026-12-01"),
                   row(4, work_mode="",description="Office-based")])
    assert [p.work_mode for p in s["deduped_postings"]] == ["onsite","hybrid","remote","unknown","onsite"]
    assert s["assumptions"]


def test_local_skill_scan_and_batch_errors(monkeypatch):
    monkeypatch.setattr(analyzer,"LOCAL",True)
    s = normalize([row(description="x"*5000 + " Required skills include K8s, Postgres.")])
    task = analyzer.fan_out_batches(s)[0].arg
    model = MagicMock()
    monkeypatch.setattr(analyzer, "get_llm", lambda:model)
    invoke=model.with_structured_output.return_value.with_retry.return_value.invoke
    invoke.return_value=analyzer.SkillInventory(skills=["Imaginary","Postgres"])
    result=analyzer.analyze_batch_node(task)["batch_results"][0]
    assert set(result.extracted_skills["1"]) == {"Kubernetes","PostgreSQL"}
    assert "K8s" in invoke.call_args.args[0][1].content
    analyzer.analyze_batch_node(task)
    assert invoke.call_count == 1
    analyzer._skill_inventory.cache_clear()
    invoke.side_effect=TimeoutError()
    s.update(analyzer.analyze_batch_node(task))
    assert aggregator.aggregate_evidence_node(s)["aggregated_facts"]["analysis_errors"]
    with pytest.raises(ValueError):
        analyzer.analyze_batch_node({})
    for factor in (2,41):
        with pytest.raises(ValueError):
            analyzer.analyze_batch_node({"batch_input":BatchInput(batch_id="a",postings=s["deduped_postings"]*factor)})
    assert analyzer.analyze_batch_node({"batch_input":dict(batch_id="b", postings=[])})["batch_results"]


def test_coverage_guards():
    s=normalize([row()])
    for bad in [dict(broadening_attempt=-1), dict(deduped_postings={}),
                dict(deduped_postings=s["deduped_postings"]*2)]:
        with pytest.raises((ValueError,TypeError)):
            validate_evidence_node(bad)
    assert route_after_evidence({"broadening_attempt":2})=="empty_evidence"
    assert route_after_evidence({**s, "broadening_attempt":2})=="analyze"
    assert route_after_evidence({"deduped_postings":[0]*15})=="analyze"
    with pytest.raises(ValueError):
        aggregator.aggregate_evidence_node(s)
    b=analyzer.analyze_batch_node(analyzer.fan_out_batches(s)[0].arg)["batch_results"][0]
    for batches in [[b,b],[b,b.model_copy(update={"batch_id":"another"})],
                    [b.model_copy(update={"analyzed_posting_ids":["bad"]})],
                    [b.model_copy(update={"extracted_skills":{"invalid":[]}})]]:
        with pytest.raises(ValueError):
            aggregator.aggregate_evidence_node(dict(s,batch_results=batches))


def test_local_preferences_persist_and_clear(tmp_path,monkeypatch):
    monkeypatch.setattr(preferences,"DB",tmp_path/"prefs.db")
    assert preferences.stored_preferences().currency=="auto"
    preferences.stored_preferences("save",dict(location="Austin",currency="INR",work_mode="hybrid",scope="local"))
    prefs=preferences.stored_preferences().model_dump()
    updated,_=preferences.apply_defaults(intent(location=""),"Backend Engineer",prefs)
    assert (updated.location,updated.target_currency,updated.work_mode)==("Austin","INR","hybrid")
    i=intent(location="Seattle",work_mode="remote")
    assert preferences.apply_defaults(i,"Seattle remote USD", prefs)[0] == i
    plan=planner.plan_search_node(dict(parsed_intent=i, preferences=prefs,broadening_attempt=2))
    assert plan["search_plan"].location_query=="Seattle"
    assert preferences.stored_preferences("clear").currency=="auto"
    with pytest.raises(ValidationError):
        preferences.stored_preferences("save", {"secret":"x"})


def test_interpretation_verifies_quantities(monkeypatch):
    s=run_scout("Data Analyst, Bangalore",thread_id=uuid4().hex)
    brief=s["market_brief"]
    model=MagicMock()
    invoke=model.with_structured_output.return_value.invoke
    monkeypatch.setattr(brief_generator,"LOCAL",True)
    monkeypatch.setattr(brief_generator,"get_llm",lambda:model)
    for focus,action in [("skill","lead_with_skills"),("pay","publish_band"),("activity","expand_sample")]:
        invoke.return_value={"focus":focus,"action":action}
        result=brief_generator.generate_brief_node(s)["market_brief"]
        assert result.compensation==brief.compensation and result.recommendations.rationale.startswith("Check")
        assert "Synthetic" in result.summary
    invoke.return_value={"focus":"skill","action":"expand_sample","count":9000}
    assert "9000" not in brief_generator.generate_brief_node(s)["market_brief"].summary
    c=brief.compensation
    assert outlook(20,15,10,c,brief.top_skills,15)[0]=="Hard to fill"
    assert outlook(20,1,2,c,[],15)[0]=="Favourable"
    assert outlook(20,8,5,c,[],15)[0]=="Competitive"
    assert outlook(20,8,5,c.model_copy(update={"usable_full_time_count":0}),[],15)[1]



@pytest.mark.parametrize("value,expected", [
    ("on-site", "onsite"), ("work_from_home", "remote"), ("wfh", "remote"),
    ("office-based", "onsite"), ("on site", "onsite"),
])
def test_explicit_work_mode_alias(value, expected):
    from scout.nodes.normalizer import _infer_work_mode
    assert _infer_work_mode({"work_mode": value}) == expected
    assert _infer_work_mode({"description": "remotely operated machinery"}) == "unknown"


def test_scope_preference_also_limits_incidental_comparison_rows():
    state = dict(raw_postings=[row(), row(2, location="Round Rock, TX"), row(3, location="Dallas, TX")],
                 parsed_intent=intent())
    for widest, expected in [("local", set()), ("nearby", {"nearby"}), ("region", {"nearby", "region"})]:
        result = normalize_filter_dedupe_node(dict(state, preferences={"scope": widest}))
        assert len(result["deduped_postings"]) == 1
        assert {k for k, v in result["comparison_postings"].items() if v} == expected


@pytest.mark.parametrize("title,accepted", [
    ("Senior Data Analyst", True), ("Data Engineer", False),
    ("Data Scientist", False), ("Data Modeller", False),
    ("Analyst - Data Engineer", False), ("Data Governance Lead", False),
    ("Reporting Analyst", True), ("Business Intelligence Analyst", True),
])
def test_analyst_occupation_gate(title, accepted):
    assert bool(normalize([row(title=title)], role="Data Analyst")["deduped_postings"]) == accepted


def test_seniority_conflicts_and_backend_alias():
    results = normalize([row(title="Senior Back-end Developer"), row(2, title="Junior Backend Engineer")],
                        seniority="Senior")
    assert [p.id for p in results["deduped_postings"]] == ["1"]


def test_multibyte_snippet_batch_size(monkeypatch):
    monkeypatch.setattr(analyzer, "LOCAL", True)
    state = normalize([row(i, description="a" * 499 + chr(8230)) for i in range(21)])
    assert [len(t.arg["batch_input"].postings) for t in analyzer.fan_out_batches(state)] == [10, 10, 1]


def test_skills_from_shortened_ad_and_title():
    state = normalize([row(title="Backend Engineer, Python",
                           description="R&D, CI/CD, Java/Python/Go and microservices architecture...")])
    skills = analyzer._match_skills(state["deduped_postings"],
        ["CI/CD", "Java/Python/Go", "Microservices architecture", "Imaginary"])
    assert set(skills["1"]) == {"CI/CD", "Java", "Python", "Go", "Microservices"}
    state.update(analyzer.analyze_batch_node(analyzer.fan_out_batches(state)[0].arg))
    facts = aggregator.aggregate_evidence_node(state)["aggregated_facts"]
    assert any("ellipsis" in note for note in facts["limitations"])
    assert facts["insights"][0]["confidence"] == "Low"
    assert "midpoint" in facts["insights"][0]["claim"]


def test_cumulative_quota_stop_survives_evidence_validation():
    state = normalize([row()])
    state.update(search_exhausted=True, http_requests_used=2, broadening_attempt=1)
    assert validate_evidence_node(state)["search_exhausted"]
