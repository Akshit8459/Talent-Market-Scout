from uuid import uuid4
from unittest.mock import MagicMock

from pydantic import ValidationError
import pytest

from scout.graph import run_scout
from scout.nodes import brief_generator
from scout.state import MarketBrief
from scout.utils.provenance import assert_valid_provenance, ProvenanceError
from scout.utils.renderer import render_brief_json, render_brief_markdown


@pytest.fixture(scope="module")
def result():
    thread = uuid4().hex
    run_scout("Engineer, Texas", thread_id=thread)
    return run_scout("", thread_id=thread, resume=["Backend Engineer", "Austin"])


@pytest.mark.parametrize("key,value", [("posting_id", "invented"), ("url", "https://example.org/wrong"),
                                        ("source", "invented"), ("observed_at", "2001-01-01")])
def test_bad_reference(result, key, value):
    data = result["market_brief"].model_dump(mode="json")
    data["insights"][0]["evidence"][0][key] = value
    with pytest.raises(ProvenanceError):
        assert_valid_provenance(data, result["deduped_postings"])


def test_render_and_revalidate(result):
    brief = result["market_brief"]
    assert MarketBrief.model_validate_json(render_brief_json(brief)) == brief
    assert {ref.posting_id for ref in brief.sources} == {p.id for p in result["deduped_postings"]}
    markdown = render_brief_markdown(brief)
    for text in [brief.hiring_outlook_reason, brief.recommendations.suggested_salary_band,
                 brief.run_notes.questions_asked[0], brief.insights[0].claim, "P25", "P75",
                 "Lead with", "Postings analysed", brief.insights[0].evidence[0].url]:
        assert text in markdown
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(dict(brief.model_dump(), recent_postings_7d=brief.total_postings+1))


def test_bad_generation_falls_back(monkeypatch, result):
    monkeypatch.setattr(brief_generator, "OFFLINE_MODE", False)
    model = MagicMock()
    model.with_structured_output.return_value.with_retry.return_value.invoke.return_value = {}
    monkeypatch.setattr(brief_generator, "get_llm", lambda: model)
    output = brief_generator.generate_brief_node(result)
    assert output["market_brief"].total_postings == len(result["deduped_postings"])
    assert "rejected" in output["assumptions"][0]


def test_generated_summary_keeps_measured_statistics(result, monkeypatch):
    monkeypatch.setattr(brief_generator, "OFFLINE_MODE", False)
    data = result["market_brief"].model_dump()
    data["summary"] = "Demand spans multiple employers. Pay ranges appear in the sample."
    data["top_skills"] = []
    model = MagicMock()
    invoke = model.with_structured_output.return_value.with_retry.return_value.invoke
    invoke.return_value = data
    monkeypatch.setattr(brief_generator, "get_llm", lambda: model)
    brief = brief_generator.generate_brief_node(result)["market_brief"]
    assert brief.summary == data["summary"] and brief.top_skills
    data["summary"] = "There were 9999 vacancies. Demand is unlimited."
    assert "9999" not in brief_generator.generate_brief_node(result)["market_brief"].summary


def test_invalid_supporting_id(result):
    data = result["market_brief"].model_dump()
    data["top_skills"][0]["supporting_posting_ids"][0] = "unknown"
    with pytest.raises(ProvenanceError):
        assert_valid_provenance(data, result["deduped_postings"])
