# Talent Market Scout | Project summary

**14 December 2026** · [Fixes and verification](QA.md) · [Architecture](ARCHITECTURE_WRITEUP.md) · [Run locally](../README.md)

The CLI and dashboard can produce a structured hiring brief, pause to clarify a request and resume on the same thread. The latest run passed **205 tests** with **93% statement coverage** of the Scout package. This revision made **zero new job API calls**.

## What works

| Area | Current behaviour |
|---|---|
| Intake | Local Qwen extracts the role, geography, currency and constraints. The agent can ask up to three questions in one round. |
| Retrieval | Adzuna is required in live mode. Greenhouse, Jobicy and Himalayas are optional supplements. Two broader plans are allowed within the request budget. |
| Analysis | The agent deduplicates listings, separates nearby markets, counts each skill once per posting and computes annual pay quartiles. |
| Evidence | Reports include source references, confidence, assumptions, salary coverage and answers to clarification questions. |
| Controls | The desktop dashboard shows active preferences, lets the user bypass them, supports cancellation and reports local request headroom when configured. |

## Previously verified live samples

Four [Adzuna API](https://www.adzuna.co.uk/) requests returned 200 records. These saved reports used local Qwen and the original responses. They are snapshots from the earlier evaluation.

| Market | Unique matches | Disclosed pay | Comparable full-time ranges | Median annual midpoint |
|---|---:|---:|---:|---:|
| [Data Analyst in Bangalore](../samples/live/clear/brief.md) | 50 | 5 | 4 | INR 1,275,000 |
| [Backend Engineer in Austin](../samples/live/ambiguous/brief.md) | 8 | 5 | 3 | USD 170,000 |

Both pay samples are small. The API shortened all 58 retained descriptions. A skill mention can describe a team or employer. Check the full adverts before treating it as a requirement. The Austin evaluation stopped before sending wider queries.

## Evaluation limits

The local usage counter records reservations on one installation. Check the provider account before using a limited key. The bundled examples and regression tests run without credentials.

To measure precision and recall, label a broader set of real listings and compare the agent's decisions with human judgements. The current tests cover software behaviour and evidence integrity. They cannot establish accuracy across every job market.
