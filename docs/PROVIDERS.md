# Providers and cost controls

## Local inference

The Windows x64 installer downloads [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and [Qwen3 1.7B Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF). It checks SHA-256 hashes before installation under %LOCALAPPDATA%/TalentMarketScout. The model download is about 1.28 GB. Files remain outside Git. Run the installer with the app stopped.

The process starts an authenticated server on a random loopback port and shuts it down on normal exit. It uses CPU and RAM with no hosted model subscription or metered tokens. Each request has an 8,192-token context window. The app limits response size, groups up to 40 short postings per batch and reduces the limit to ten for snippets of 501 to 550 bytes and five for longer text. The model proposes skills from excerpts. The validator checks candidates and known aliases against each title and its available description. Long runs can take several minutes and skill mentions late in a posting may be missed.

| Settings | Model | Job data |
|---|---|---|
| OFFLINE_MODE=true, LOCAL_ON_FIXTURES=false | Deterministic demo | Synthetic |
| OFFLINE_MODE=true, LOCAL_ON_FIXTURES=true, LLM_PROVIDER=local | Local Qwen | Synthetic |
| OFFLINE_MODE=false, LLM_PROVIDER=local | Local Qwen | Adzuna required, add-ons optional |

OpenAI and Gemini are optional hosted providers and may incur charges. There is no automatic cloud fallback. Environment variables override the project .env file. Restart the process after changing configuration.

## Adzuna is required for live research

[Adzuna terms](https://developer.adzuna.com/docs/terms_of_service) describe free evaluation access and trial restrictions for organizational use. The [activation page](https://developer.adzuna.com/signup/success) describes limited test calls. Leave live mode disabled until Adzuna confirms eligibility for ongoing free use.

Only if authorized, supply ADZUNA_APP_ID and ADZUNA_APP_KEY using private environment variables or a private .env. Keep credentials out of shared folders and chat. To deliberately check the connection, run the following with the virtual environment active.

~~~powershell
python scripts/check_providers.py --adzuna
~~~

That flag attempts one request without retries, regardless of OFFLINE_MODE. Normal live runs require OFFLINE_MODE=false and can consume multiple calls. Check the [Adzuna API documentation](https://developer.adzuna.com/overview) and preserve source attribution.

### Protecting a small allowance

Set `ADZUNA_TOTAL_LIMIT` to an integer to cap dispatches across processes for one key and OS user on this machine. Zero blocks all Adzuna requests. A blank value disables the cumulative limit. The eight-request workflow budget still applies separately. Each network attempt reserves an exclusive numbered file under the local user data directory before dispatch, including retries. The reservation directory uses a hash of the key. Requests rejected at the cap do not count as HTTP traffic. Offline fixtures and supplemental feeds do not consume this allowance.

Keep the same ceiling configured on each launch. This local counter cannot see other machines or requests sent outside this app, and it does not reset on provider billing dates. The provider dashboard is authoritative for the account balance.

## Repeated searches and cancellation

The Adzuna tool caches up to 64 nonempty pages in process memory for 900 seconds. Set `ADZUNA_CACHE_SECONDS=0` to disable it or choose up to 3600 seconds. Each entry is specific to the application, key fingerprint, search terms, country, page and recency. Hits are recorded in run notes and consume no HTTP allowance. Requests already in flight can still overlap. Supplemental feeds are separate. A second in-memory cache stores up to 32 successful Qwen skill inventories keyed by the exact input excerpts. Restarting the process clears both caches.

The dashboard displays the remaining local cap only when configured in live mode. Cancel stops at a Streamlit update. A provider request or local generation already underway may finish. The elapsed time is measured separately for each start or resume.

## Optional public feeds

Set JOB_ADDONS=greenhouse,jobicy,himalayas to enable all three in live runs. Empty disables them. The graph only supplements a successful primary response and shares the eight-request budget with Adzuna. Each board or feed consumes one request without the Adzuna credentials.

- [Greenhouse](https://developers.greenhouse.io/job-board.html) searches configured employer boards. GREENHOUSE_BOARDS=stripe,airbnb is a starting point. The adapter uses first publication dates, city text and role variants. Coverage is limited to these employers.
- [Jobicy](https://jobicy.com/jobs-rss-feed) and [Himalayas](https://himalayas.app/api) run for explicitly remote searches. They use country and keyword filters. Jobicy is configured for India and the US. Check each listing for geographic restrictions. Remote counts do not measure local supply.
- With the environment active, run python scripts/check_providers.py --addons to check these endpoints independently. It sends sample searches to the public APIs. Counts are candidates before final relevance checks. Providers may throttle, change or withdraw access.

The model-only diagnostic is python scripts/check_providers.py --local. It checks structured intake, prepares a search tool call without dispatch, and extracts skills from a synthetic posting. It never sends the example request to Adzuna.
