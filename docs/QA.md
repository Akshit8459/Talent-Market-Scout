# Talent Market Scout | Fixes and verification

**14 December 2026** · [Project summary](STATUS.md) · [Test checklist](TASKS.md) · [Provider setup](PROVIDERS.md)

## What changed

| Problem | Correction | Evidence |
|---|---|---|
| An unanswered request could search a made-up market | Missing role or location after clarification now ends the run before retrieval. Named regions remain usable. | Graph tests assert zero requests and zero search plans. |
| A request could require both remote and onsite work | The agent asks which constraint applies. It also handles full-time and part-time conflicts. | Tests cover choices, negation, explicit answers and unresolved conflicts. |
| Abbreviations lost relevant matches | Added role equivalents such as RN, QA, UX and SRE, and preserved distinctions between C, C++ and C#. | Positive and negative title tests. |
| A city spelling could exclude suitable jobs | Expanded city names and nearby areas. A foreign city with the same name stays excluded. | Geography tests include Chennai, Kolkata, Boston and Chicago. |
| Short snippets lost skill context | Local extraction includes titles for shortened listings. Added healthcare, marketing and finance terminology. | Tests cover BLS, EHR, SEO, GA4 and financial modeling. |
| Repeated queries could waste calls | A short-lived page cache skips identical Adzuna requests. Successful local skill inventories can also be reused. | Mocked tests check expiry, pagination, result isolation and quota accounting. |
| Saved filters could silently produce an empty brief | The request form shows active defaults and offers a per-search override. | An Edge browser check returned ten Bangalore fixture matches with the remote-only default bypassed. |
| Users lacked control over long runs | Added elapsed time, batch counts, cancellation, clarification discard and pay coverage warnings. | Browser checks covered cancellation during local Qwen operation, discard, missing details and successful report rendering. |

## Verification

The suite grew from 178 to **205 passing tests**. Statement coverage was **93%** for `src/scout`. Dependency checks and Git whitespace checks passed. The automated tests use fixtures, saved reports and mocked transports. No new live provider requests were needed.

From the repository root with the environment activated, run

```powershell
python -m pytest -q --cov=scout --cov-report=term-missing
python -m pip check
git diff --check
```

## Limits to keep in mind

- A cache hit avoids a repeated fetch. Cold searches can still take several minutes on CPU. No new end-to-end speed benchmark was performed.
- Cancellation acts at progress updates. An already dispatched request can still count toward a provider limit.
- The dashboard shows remaining local reservations only when a cap is configured. Other clients and provider-side adjustments are outside its view.
- The latest role and skill additions were tested offline. Historical market samples were retained unchanged.
