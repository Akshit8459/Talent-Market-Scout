import pytest

from scout.nodes.normalizer import normalize_filter_dedupe_node
from scout.state import ParsedIntent
from scout.tools.adzuna import _load_offline_fixture
from scout.utils.salary import normalize_salary, salary_distributions
from scout.utils.skills import canonicalize_skills


@pytest.mark.parametrize("value,period,currency,expected", [
    (30, "hourly", "USD", 62400), (5000, "monthly", "USD", 60000),
    (830000, "annual", "INR", 8980.24), (None, "annual", "USD", None),
    (50000, "unknown", "USD", None), ("bad", "annual", "USD", None),
])
def test_normalization(value, period, currency, expected):
    result = normalize_salary(posting_id="1", minimum=value, maximum=value,
                              currency=currency, period=period, target_currency="USD")
    if expected is None:
        assert result.normalization is None and result.excluded_reason
    else:
        assert result.normalization.annual_min == expected


def test_filter_dedupe_and_compensation():
    row = _load_offline_fixture("Data Analyst", "Bangalore", "in", 1)[0]
    rows = [dict(row, company={"display_name": str(i)}, id=str(i),
                 location={"display_name": "Bangalore"}, salary_min=500000 + 100000*i,
                 salary_max=1000000 + 100000*i) for i in range(5)]
    rows[3]["contract_type"] = "contract"
    rows[4]["salary_is_predicted"] = "1"
    rows += [rows[0], dict(rows[0], id="repeat"), dict(rows[0], id="bad", title="Civil Engineer")]
    state = dict(raw_postings=rows, parsed_intent=ParsedIntent(
        role="Data Analyst", location="Bangalore", target_currency="INR", is_ambiguous=False))
    postings = normalize_filter_dedupe_node(state)["deduped_postings"]
    assert len(postings) == 5
    assert postings[4].salary_normalization is None
    assert postings[3].employment_type == "contract"
    stats = salary_distributions(postings)
    assert stats["min_salary_distribution"].p25 == 550000
    assert stats["max_salary_distribution"].p75 == 1150000
    assert stats["midpoint_median"] == 850000


def test_skill_aliases():
    assert canonicalize_skills(["Postgres", "PostgreSQL", "K8s", "Kubernetes"]) == [
        "PostgreSQL", "Kubernetes"]
