"""Independent connection checks. No Adzuna usage without --adzuna."""
import argparse
import os
from uuid import uuid4


def local():
    from scout.nodes.intake import intake_node
    from scout.nodes.validate_request import validate_request_node
    from scout.nodes.planner import plan_search_node
    from scout.nodes.fetcher import fetch_agent_node
    from scout.nodes.analyzer import fan_out_batches, analyze_batch_node
    from scout.nodes.normalizer import normalize_filter_dedupe_node
    from scout.tools.adzuna import _load_offline_fixture

    state = intake_node({"raw_request": "Data Analyst, Bangalore"})
    state.update(validate_request_node(state))
    intent = state["parsed_intent"]
    if intent.is_ambiguous or intent.role.lower() != "data analyst" or intent.target_currency != "INR":
        raise ValueError("Unexpected intent")
    print("Local intake:", intent.role, intent.location, intent.target_currency, flush=True)
    state.update(plan_search_node(state))
    calls = fetch_agent_node(state)["messages"][0].tool_calls
    if not calls or calls[0]["args"]["country"] != "in":
        raise ValueError("Missing tool call")
    print("Local model proposed", calls[0]["name"], "(not sent)", flush=True)
    state["raw_postings"] = _load_offline_fixture("Data Analyst", "Bangalore", "in", 1)[:1]
    state.update(normalize_filter_dedupe_node(state))
    batch = analyze_batch_node(fan_out_batches(state)[0].arg)["batch_results"][0]
    if batch.analysis_errors or not any(batch.extracted_skills.values()):
        raise ValueError("Skill extraction failed")
    print("Local skill extraction on a synthetic row:", list(batch.extracted_skills.values())[0], flush=True)


def addon(source, country, city, title):
    from scout.state import SearchPlan
    from scout.tools.addons import fetch

    plan = SearchPlan(title_variants=[title], country_code=country, location_query=city, days_back=90)
    rows = fetch(source, plan, uuid4().hex)
    print(f"{source} {country} {city}: {len(rows)} candidates before relevance filtering")


def primary():
    from scout import config
    from scout.tools.adzuna import _call_adzuna_api
    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        raise ValueError("Credentials missing")
    # Use the undecorated function for exactly one request, with no automatic retry.
    rows, _ = _call_adzuna_api.__wrapped__("Data Analyst", "Bangalore", "in", 1, 30, uuid4().hex)
    print("Adzuna accepted one request. Listings returned:", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--addons", action="store_true")
    parser.add_argument("--adzuna", action="store_true", help="Consumes one authorized Adzuna call")
    args = parser.parse_args()
    os.environ.update(OFFLINE_MODE="false", LLM_PROVIDER="local", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    from scout import config
    print("Adzuna credentials:", "present" if config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY else "missing")
    if not args.adzuna:
        print("Adzuna live check skipped. No Adzuna requests will be sent.")
    checks = []
    if args.local:
        checks.append(("local", local, ()))
    if args.addons:
        for case in [("greenhouse:stripe", "in", "Bangalore", "Engineer"),
                     ("greenhouse:airbnb", "us", "San Francisco", "Engineer"),
                     ("jobicy", "us", "Remote", "Python"),
                     ("himalayas", "in", "Remote", "Python")]:
            checks.append((case[0], addon, case))
    if args.adzuna:
        checks.append(("Adzuna", primary, ()))
    failed = False
    for name, run, params in checks:
        try:
            run(*params)
            print("PASS", name, flush=True)
        except Exception as exc:
            # Never print an HTTP exception with query-string credentials.
            print("FAIL", name, type(exc).__name__, getattr(getattr(exc, "response", None), "status_code", ""), flush=True)
            failed = True
    raise SystemExit(int(failed))
