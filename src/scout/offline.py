"""Local fixture adapter for the two example markets. No network calls."""

import re
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage

from scout.state import BatchLLMResponse, ParsedIntent, SearchPlan


class FixtureModel:
    """Implement the small subset of the model interface used by the graph."""

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def with_retry(self, **kwargs):
        return self

    def bind_tools(self, tools):
        self.schema = None
        return self

    def invoke(self, messages):
        text = messages[-1].content
        if self.schema is ParsedIntent:
            role, _, location = text.splitlines()[-1].partition(",")
            location = location.strip()
            from scout.nodes.planner import _country_from_location
            from scout.nodes.normalizer import COUNTRY_CURRENCY
            currency = COUNTRY_CURRENCY.get(_country_from_location(location), "USD")
            return ParsedIntent(role=role.strip(), location=location,
                                target_currency=currency, is_ambiguous=False)
        if self.schema is SearchPlan:
            fields = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
            return SearchPlan(title_variants=[fields["Role"]], location_query=fields["Location"],
                              country_code="in" if fields["Target currency"] == "INR" else "us")
        if self.schema is BatchLLMResponse:
            items = []
            for block in text.split("Posting ID: ")[1:]:
                skills = re.search(r"Required skills include (.*?)\.", block)
                items.append(dict(posting_id=block.splitlines()[0],
                                  raw_skills=skills[1].split(", ") if skills else []))
            return BatchLLMResponse(items=items)
        if self.schema is None:
            plan = SearchPlan.model_validate_json(text.split("\n\n")[1])
            if isinstance(messages[-2], ToolMessage):
                return AIMessage(content="Fixture page collected.")
            args = dict(what=plan.title_variants[0], where=plan.location_query,
                        country=plan.country_code, days_back=plan.days_back,
                        page=1 + sum(isinstance(m, ToolMessage) for m in messages))
            return AIMessage(content="", tool_calls=[
                dict(name="search_jobs", args=args, id=uuid4().hex)
            ])
        raise ValueError("Unsupported fixture operation")
