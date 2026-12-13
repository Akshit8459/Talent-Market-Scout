# Talent Market Scout

A hiring manager asks for an engineer in Texas. A software role in Austin and a civil role in Dallas would produce different salary bands. The agent resolves that ambiguity before spending a search request.

## Graph and state

The CLI and Streamlit dashboard share a LangGraph StateGraph. Its typed ScoutState holds the original request, parsed intent, clarification history, plan, tool messages, request count, accepted postings, batch results and brief. Pydantic validates the objects passed between nodes. The model interprets language and selects tools. Python computes the published figures so a reviewer can reproduce them from the accepted records.

## Human review

A clear request goes straight to planning. Missing details or conflicting constraints trigger up to three questions through interrupt(). An in-memory checkpoint preserves the thread. Command(resume=...) returns answers to that thread, and validation runs again. A missing role or location stops retrieval. A named region can remain broad. An optional second pause lets the user edit the plan.

## Search and analysis

The model chooses searches through a bound LangChain tool. Adzuna is the primary source. Optional feeds share an eight-request budget, including retries. Fewer than 15 relevant jobs can trigger two wider plans, extending the window from 30 to 60 to 90 days. Nearby jobs stay separate from local counts.

LangGraph Send splits postings into batches of at most 40. The merge checks for missing or duplicate IDs. Each skill counts once per listing. Pay quartiles use comparable annual full-time ranges. Predicted pay is excluded. The brief links findings to sources. High confidence requires 20 supporting postings and 50% coverage, Medium requires 8 and 20%, and weaker evidence is Low.

## What can go wrong

The two live searches retained 58 postings. Every description was shortened, so a missing skill may simply fall outside the excerpt. Matching title, employer and location can also merge distinct openings. Only four Bangalore and three Austin listings had comparable pay. Both outlooks are provisional because vacancies alone cannot establish candidate supply. Restarting the process loses paused threads.

## Next experiment

Compare role matches and extracted skills against human reviews of complete adverts across several professions. Then test the hiring outlook against observed time to fill before using it for staffing forecasts.
