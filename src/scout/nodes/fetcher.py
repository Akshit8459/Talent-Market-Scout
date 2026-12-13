
"""LLM-driven job-search controller with a pre-dispatch budget guard."""

from __future__ import annotations

import json

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
    HumanMessage,
    SystemMessage,
)

from scout.config import LOCAL, OFFLINE_MODE, MAX_HTTP_REQUESTS, get_llm
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs


FETCHER_SYSTEM_PROMPT = """
You are the job-search controller for a Talent Market Scout Agent.

You have access to the search_jobs tool. Use it to retrieve job postings
matching the approved search plan.

Search strategy:
1. Use the exact role and location variants from the search plan.
2. Search only within the supplied country code and recency window.
3. Prefer separate targeted searches over unrelated broad searches.
4. Do not invent job postings, employers, URLs, or salary information.
5. Do not repeat an identical search request.
6. Use the tool only when it can retrieve relevant job-posting evidence.
7. Respect the search plan's target posting count.
8. If the available tool budget is insufficient, prioritize the most
   relevant title and location combinations.

After tool results are returned, determine whether another search is useful.
Do not claim that the market has been comprehensively searched unless
the available evidence supports that conclusion.
"""


def _build_messages(state: ScoutState) -> list[BaseMessage]:
    """Build the controller conversation from the current graph state."""
    plan = state.get("search_plan")

    if plan is None:
        raise ValueError("search_plan is required before fetching postings.")

    messages: list[BaseMessage] = [
        SystemMessage(content=FETCHER_SYSTEM_PROMPT)
    ]

    # The controller only needs page counts, never raw job descriptions.
    for message in state.get("messages", []):
        if isinstance(message, ToolMessage):
            try:
                payload = json.loads(message.content)
                summary = {"status": payload["status"], "count": len(payload["postings"]),
                           "used": payload["http_requests_used"]}
            except (TypeError, ValueError, KeyError):
                summary = {"status": "error"}
            message = message.model_copy(update={"content": json.dumps(summary)})
        messages.append(message)

    messages.append(
        HumanMessage(
            content=(
                "Execute the following search plan using search_jobs:\n\n"
                f"{plan.model_dump_json(indent=2)}\n\n"
                f"HTTP slots left: {MAX_HTTP_REQUESTS - state.get('http_requests_used', 0)}. "
                "Choose approved titles and pages. Stop without a call if results are sufficient "
                "or no additional useful page remains."
            )
        )
    )

    return messages


def fetch_agent_node(state: ScoutState) -> dict:
    """
    Invoke the LLM with search_jobs and cap tool calls before ToolNode.

    The HTTP budget is a dispatch-level guard. The search_jobs tool itself
    must enforce the hard budget for every actual HTTP request, including
    pagination and retries.
    """
    used = max(0, state.get("http_requests_used", 0))
    remaining = max(0, MAX_HTTP_REQUESTS - used)

    if remaining == 0 or state.get("search_exhausted"):
        return {
            "messages": [
                AIMessage(
                    content=(
                        "HTTP search budget exhausted. No additional "
                        "search tool calls will be dispatched."
                    )
                )
            ],
            "search_exhausted": True,
        }

    plan = state.get("search_plan")
    after_tools = isinstance((state.get("messages") or [None])[-1], ToolMessage)
    reserve = max(0, 2 - state.get("broadening_attempt", 0))
    previous = [c["args"] for m in state.get("messages", []) if isinstance(m, AIMessage)
                for c in m.tool_calls if c["name"] == search_jobs.name]
    current = [a for a in previous if plan and a.get("days_back") == plan.days_back]
    if after_tools and (OFFLINE_MODE or remaining <= reserve or len(current) >= 3
                        or (plan and len(state.get("raw_postings", [])) >= plan.target_postings)):
        return {"messages": [AIMessage(content="Evaluate the retrieved evidence before broadening.")]}

    if state.get("api_error"):
        return {"messages": [AIMessage(content="Search stopped after an API error.")]}

    llm = get_llm()
    tool_enabled_llm = (llm.bind_tools([search_jobs], tool_choice="required")
                        if LOCAL and not after_tools else llm.bind_tools([search_jobs]))

    response = tool_enabled_llm.invoke(_build_messages(state))

    if not isinstance(response, AIMessage):
        raise TypeError(
            "The tool-enabled chat model must return an AIMessage."
        )

    tool_calls = response.tool_calls

    if not tool_calls:
        return {"messages": [response]}

    # Cap the number of calls passed to LangGraph's ToolNode.
    plan = state["search_plan"]
    allowed_tool_calls = []
    limit = max(1, min(remaining - reserve, 3 - len(current)))
    for call in tool_calls:
        if len(allowed_tool_calls) >= limit:
            break
        if call["name"] != search_jobs.name:
            continue
        args = call["args"]
        title = args.get("what")
        if title not in plan.title_variants:
            title = plan.title_variants[0]
        page = args.get("page", 1)
        approved = {
            "what": title, "where": plan.location_query,
            "country": plan.country_code, "days_back": plan.days_back,
            "page": (state.get("broadening_attempt", 0) + 1 if LOCAL and OFFLINE_MODE
                     else page if isinstance(page, int) and page > 0 else 1),
        }
        if approved in previous or any(c["args"] == approved for c in allowed_tool_calls):
            continue
        allowed_tool_calls.append({**call, "args": approved})

    if allowed_tool_calls != tool_calls:
        response = response.model_copy(
            update={"tool_calls": allowed_tool_calls,
                    "additional_kwargs": {k: v for k, v in response.additional_kwargs.items() if k != "tool_calls"}}
        )

    return {"messages": [response]}
