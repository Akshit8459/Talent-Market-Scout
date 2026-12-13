# Talent Market Scout

Turn a hiring request into a brief with posting volume, recent demand, employers, advertised pay, skills, recommendations and an evidence trail. The CLI and Streamlit app use the same LangGraph workflow.

[Watch the walkthrough (2:49)](demo/walkthrough.mp4) | [One-page write-up (PDF)](docs/ARCHITECTURE_WRITEUP.pdf) | [Architecture (Markdown)](docs/ARCHITECTURE_WRITEUP.md)

[Project summary](docs/STATUS.md) | [Test results](docs/TASKS.md) | [Implementation notes](docs/QA.md) | [Model and API setup](docs/PROVIDERS.md)

The [screen recording](demo/README.md) uses synthetic narration and includes English captions. Download the MP4 if the browser preview is unavailable. The first two local examples need no API key or model download.

## Run locally

Use Python 3.12 or newer. The project was tested on Windows with Python 3.14.2. Run these PowerShell commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
$env:OFFLINE_MODE = "true"
.\.venv\Scripts\python.exe main.py --request "Data Analyst, Bangalore"
.\.venv\Scripts\python.exe main.py --request "Engineer, Texas"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, use `python3 -m venv .venv`, replace the Windows interpreter path with `.venv/bin/python` and run `export OFFLINE_MODE=true`.

The first example runs directly. For the second, enter **Backend Engineer** and **Austin**. The CLI overwrites `outputs/brief.json` and `outputs/brief.md` on each completed run. Streamlit offers separate downloads.

The dashboard shows progress, skills, employers, pay quartiles, search attempts and supporting listings. Nearby and regional comparisons stay separate from the target market. Review active defaults above the Run button. Uncheck **Use saved defaults** to bypass them for one search. Use **Cancel research** to stop at a progress update or **Discard request** to abandon a clarification. Use the sidebar to save or clear desktop defaults for location, currency, work mode, employment and maximum search area. These settings persist in a local SQLite database shared by browser sessions for this OS account. Run the app on loopback for single-user use.

## Real-data examples

These reports use [The Adzuna API](https://www.adzuna.co.uk/) and local Qwen. Each run used two search responses. The final calculations reused those records after review. The evaluation budget blocked wider queries for Austin.

| Original request | Result | Files |
|---|---|---|
| Data Analyst, Bangalore | No pause. 50 unique matches, four comparable pay ranges. | [Markdown](samples/live/clear/brief.md) / [JSON](samples/live/clear/brief.json) |
| Engineer, Texas | Two questions narrowed it to Backend Engineer in Austin. Eight unique matches, three comparable pay ranges. | [Markdown](samples/live/ambiguous/brief.md) / [JSON](samples/live/ambiguous/brief.json) |

All descriptions were snippets. Skill mentions can reflect team descriptions, and both salary samples are small. Each outlook is provisional. The JSON files include every retained source reference. Run `python -m pytest tests/test_saved_briefs.py` to check the saved files without contacting providers.

## Synthetic examples

These runs use synthetic postings and local model substitutes. Their figures have no evidentiary value for a real hiring decision. The demo adapter accepts **role, location** and extracts skills from the fixture format. It exercises the graph, pauses, tool calls, filtering, aggregation and exports without credentials. It does not simulate arbitrary natural language, geography or date filters.

| Request | Behaviour | Brief |
|---|---|---|
| Data Analyst, Bangalore | No questions, 10 unique postings | [Markdown](samples/synthetic/clear/brief.md) · [JSON](samples/synthetic/clear/brief.json) |
| Engineer, Texas | Two questions, 10 unique Backend Engineer postings in Austin | [Markdown](samples/synthetic/ambiguous/brief.md) · [JSON](samples/synthetic/ambiguous/brief.json) |

To regenerate both examples run `python scripts/samples.py` with the environment activated and optional approval disabled. Output goes to `samples/synthetic/` or `samples/live/` according to the mode. The seven-day count changes with the clock.

## Choose a model and job sources

The [provider guide](docs/PROVIDERS.md) covers local inference, verification and access requirements. Live mode requires Adzuna. Greenhouse, Jobicy and Himalayas can supplement a successful primary response.

For local inference on Windows x64 after the editable installation, run these commands from the repository root.

~~~powershell
.\.venv\Scripts\python.exe scripts/install_local.py
.\.venv\Scripts\python.exe scripts/check_providers.py --local --addons
$env:LLM_PROVIDER = "local"
$env:OFFLINE_MODE = "true"
$env:LOCAL_ON_FIXTURES = "true"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~

Local Qwen uses the CPU. In this configuration jobs remain synthetic. The provider diagnostic queries public feeds with sample searches and makes zero Adzuna requests. Set LOCAL_ON_FIXTURES=false for the quick deterministic demo. Live Adzuna was verified with local Qwen. Optional cloud models were not exercised.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q --cov=scout
.\.venv\Scripts\python.exe -m pip check
```

The suite forces offline settings. Transport tests mock HTTP responses. The large-market test passes 250 distinct postings through seven parallel batches and checks the merge. Regenerate fixtures with `python scripts/generate_fixtures.py`.

## Reading a brief

- The count covers unique relevant listings collected within eight search attempts at the HTTP layer. One initial search and up to two broader plans share this budget. Fixture pages consume simulated slots.
- Confidence is a support heuristic. High requires at least 20 postings and 50% coverage, Medium requires 8 and 20%, and other results are Low. This guards against generalizing from a few examples. It cannot correct sampling bias.
- Salary disclosure counts positive advertised amounts, including partial ranges. Usable coverage counts comparable full-time ranges. Both measures use all unique relevant postings as the denominator. Hourly pay assumes 2,080 hours annually. Monthly pay uses 12 months. Predictions are excluded from disclosure. Incomplete ranges and contractor pay are excluded from quartiles. Currency conversions use the [ECB reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html) captured on 2026-12-11. The midpoint distribution summarizes typical pay. The suggested range uses the medians of lower and upper bounds.
- The hiring outlook estimates employer competition. Below 15 postings or five comparable pay ranges the required label defaults to Competitive with an explicit uncertainty warning. Vacancy data alone cannot establish candidate supply.
- After one clarification round, a missing role or location, or unresolved conflicting constraints, stop the search before dispatch. A named state can still be searched statewide. Geographic aliases and job synonyms are incomplete. Deduplication can merge separate vacancies with identical title, employer and location. In-memory checkpoints last only for the current process. See the write-up for trade-offs.
