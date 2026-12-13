"""Validate saved examples without sending requests to any provider."""
from urllib.parse import parse_qs, urlsplit

import pytest

from scout.config import SAMPLES_DIR
from scout.state import MarketBrief
from scout.utils.renderer import render_brief_markdown


@pytest.mark.parametrize("source", ["live", "synthetic"])
@pytest.mark.parametrize("case", ["clear", "ambiguous"])
def test_saved_brief(source, case):
    folder = SAMPLES_DIR / source / case
    brief = MarketBrief.model_validate_json((folder / "brief.json").read_bytes())
    markdown = (folder / "brief.md").read_text(encoding="utf-8")
    assert markdown == render_brief_markdown(brief)
    notes = brief.run_notes
    assert notes.unique_postings_analyzed == brief.total_postings > 0
    assert notes.http_requests_used <= 8
    if case == "clear":
        assert not notes.questions_asked
        assert (brief.role, brief.location) == ("Data Analyst", "Bangalore")
    else:
        assert len(notes.questions_asked) == 2
        assert set(notes.answers_received) == {"Austin", "Backend Engineer"}
        assert (brief.role, brief.location) == ("Backend Engineer", "Austin")
        assert all(q in markdown for q in notes.questions_asked)
    catalog = {ref.posting_id: ref for ref in brief.sources}
    assert len(catalog) == len(brief.sources) == brief.total_postings
    for ref in brief.sources:
        assert not {"app_id", "app_key"} & parse_qs(urlsplit(str(ref.url)).query).keys()
    for insight in brief.insights:
        assert all(catalog[ref.posting_id] == ref for ref in insight.evidence)
    for group in [*brief.top_skills, *brief.top_employers]:
        ids = set(group.supporting_posting_ids)
        assert ids <= catalog.keys() and len(ids) == group.posting_count
    pay = brief.compensation
    assert set(pay.supporting_posting_ids) <= set(pay.advertised_posting_ids) <= catalog.keys()
    if source == "live":
        assert "The Adzuna API" in markdown
        assert any(ref.source == "adzuna" for ref in brief.sources)
    else:
        assert "Synthetic" in markdown
