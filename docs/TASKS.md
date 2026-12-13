# Verification checklist

[Current status](STATUS.md) | [Corrections and browser checks](QA.md)

The automated checks use synthetic data and mocked providers. The latest local suite passed 205 tests with 93% statement coverage of `src/scout`.

## Implemented and exercised locally
- [x] Install pinned dependencies and import the package in a fresh Python environment.
- [x] Validate typed state, salary bounds, counts, quartiles and brief consistency.
- [x] Skip clarification for a clear request. Pause and resume a broad request on the original thread.
- [x] Handle partial, vague and malformed answers. Reject unknown threads and duplicate resumes.
- [x] Review and edit a search plan. Limit broadening to two retries.
- [x] Enforce the HTTP budget at dispatch and under concurrent calls.
- [x] Mock rate limits, timeouts, authentication errors, server failures and malformed responses.
- [x] Exercise sparse and empty results, deduplication, salary conversion and skill aliases.
- [x] Process 250 distinct postings in seven batches and verify complete coverage.
- [x] Reject fabricated references and inconsistent counts. Exercise structured output fallback.
- [x] Run the CLI examples and Streamlit clarification flow. Export both synthetic sample briefs.
- [x] Document setup, assumptions and failure modes. Include a narrated synthetic walkthrough.
- [x] Verify local model intake, tool-call generation and fixture skill extraction.
- [x] Query public Greenhouse boards in India and the US and check Jobicy and Himalayas independently.
- [x] Separate nearby and regional listings from local analytics. Check work mode and contract filters, salary disclosure and midpoint quartiles.
- [x] Exercise the primary provider with three optional feeds using mocked responses. Check local server startup, shutdown and error handling.
- [x] Verify that the dashboard saves and clears desktop preferences and resets its controls.

- [x] Run Data Analyst, Bangalore through the dashboard with local Qwen and synthetic postings. Validate the downloaded JSON brief, source references and provisional outlook.

## Local CPU benchmark

Run `python scripts/benchmark_local.py` with the local model installed. The benchmark starts with synthetic listings and measures normalization, parallel skill extraction and aggregation. It excludes live searches and end-to-end report latency.

| Listings | Batches | Seconds | Peak process tree RSS (MiB) | Exact skill sets |
|---|---|---|---|---|
| 50 | 2 | 36.55 | 2916 | 50 |
| 100 | 3 | 30.39 | 3002 | 100 |
| 250 | 7 | 84.83 | 3304 | 250 |

No batches failed. The same model server stayed warm after the first run. The fixture uses explicit skill lists and familiar terms covered by the alias dictionary. These figures measure the combined pipeline on that fixture only. Real descriptions require separate evaluation.

## Adzuna evaluation

Four live requests returned 200 results. Local Qwen processed two city searches. The final reports used saved responses and batch extractions to avoid repeating requests. No raw listing dump is included in the repository.

| Case | Received | Relevant before deduplication | Unique | Disclosed pay | Comparable full-time ranges |
|---|---|---|---|---|---|
| Data Analyst, Bangalore | 100 | 53 | 50 | 5 | 4 |
| Backend Engineer, Austin | 100 | 10 | 8 | 5 | 3 |

- [x] Run a clear request without a pause. Resume Engineer, Texas on the original thread with two answers.
- [x] Check all 58 source IDs and URLs against the saved responses. Recompute quartiles independently. Recount the three leading skill mentions in each sample.
- [x] Validate the saved live and synthetic reports in JSON and Markdown without network access.
- [x] Exercise the cumulative request cap with parallel calls and retries in mocked tests.

All 58 accepted listings had truncated descriptions. Skill mentions are incomplete and can reflect company context. Both outlooks are provisional. The controlled run blocked wider Austin queries before dispatch. The broadening workflow was tested with fixtures. The live evaluation does not establish general precision or recall.

## Additional hiring requests

The December 14 check used no additional job API calls. Run `python -m pytest tests/test_hiring_requests.py` to repeat the automated cases covering unfamiliar roles, partial answers, vague replies, location changes and currency preferences.

Local Qwen intake accepted Product Manager in Mumbai and Senior DevOps Engineer in Pune without a pause. It preserved the hybrid and full-time constraints for Pune. Both an unspecified developer request and a request for someone good with numbers triggered role and location questions. Replaying their parsed intents with a role and Pune as the answers selected INR during validation.

A separate relevance check reused 200 records from the two original searches. It exercised nine role and city combinations, including positive matches for Data Engineer, Business Analyst, Product Owner and Data Scientist. These records were collected for different roles. The matches and empty results cannot estimate demand for those additional roles.

## Latest regression checks

- [x] Skip retrieval when a missing role, missing location or contradictory requirement remains unresolved.
- [x] Exercise local cache expiry and separate provider reservations from cache hits.
- [x] Check role abbreviations, regional names and skill aliases across professions.
- [x] Verify cancellation, clarification discard and the saved-filter override in a local browser.

## Reproducing the demo

Follow the [quick start](../README.md) to run both sample requests in synthetic mode. The [walkthrough](../demo/README.md) identifies which screens use fixtures and which figures came from saved live responses. Public hosting is optional.
