
"""Streamlit UI for Talent Market Scout."""

from __future__ import annotations

import uuid
from threading import Event
from time import monotonic

import streamlit as st

from scout.graph import run_scout
from scout.tools.adzuna import remaining_local_calls
from scout.preferences import stored_preferences
from scout.config import MAX_HTTP_REQUESTS
import pandas as pd
import altair as alt
from scout.config import OFFLINE_MODE, LOCAL, ADZUNA_APP_ID, ADZUNA_APP_KEY, ADDONS
from scout.utils.renderer import (
    render_brief_json,
    render_brief_markdown,
)



st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Talent Market Scout")
st.caption(
    "Evidence-backed talent market research powered by LangGraph, "
    "Adzuna, and structured LLM analysis."
)

if OFFLINE_MODE:
    st.warning("Synthetic jobs. Try Data Analyst, Bangalore or Engineer, Texas.")
    st.caption("Local Qwen model on this computer" if LOCAL else "Deterministic example mode")
elif not (ADZUNA_APP_ID and ADZUNA_APP_KEY):
    st.error("Adzuna credentials are required for live searches. Use OFFLINE_MODE=true for synthetic jobs.")
    st.stop()
else:
    st.caption("Primary source: [The Adzuna API](https://www.adzuna.co.uk/)")
    remaining = remaining_local_calls()
    if remaining is not None:
        st.caption(f"{remaining} Adzuna requests left under this computer's configured cap. "
                   "Check your provider account for the actual balance.")
    if ADDONS:
        st.caption("Optional feeds: " + ", ".join(sorted(ADDONS)))

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "graph_result" not in st.session_state:
    st.session_state.graph_result = None

if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

if "request_text" not in st.session_state:
    st.session_state.request_text = ""


def get_interrupt_value(item):
    value = getattr(item, "value", item)
    return value if isinstance(value, dict) else {}


def cancel_run(signal):
    signal.set()
    st.session_state.graph_result = None
    st.session_state.pending_interrupt = None
    st.session_state.cancelled = True


if st.session_state.pop("cancelled", False):
    st.info("Research cancelled. Requests already sent may still count toward the limit.")


def research(request, **kwargs):
    signal = Event()
    started = monotonic()
    batches = 0
    st.button("Cancel research", key="cancel_" + kwargs["thread_id"],
              on_click=cancel_run, args=(signal,))
    stage = st.empty()
    detail = st.empty()
    stages = {"intake_node": (10, "Understanding the request"),
              "validate_request_node": (15, "Checking scope"),
              "plan_search_node": (22, "Planning the search"),
              "approve_plan_node": (25, "Reviewing the plan"),
              "fetch_agent_node": (35, "Searching"),
              "adzuna_tools": (42, "Reading results"),
              "collect_search_results_node": (48, "Collecting evidence"),
              "normalize_filter_dedupe_node": (56, "Checking relevance and duplicates"),
              "validate_evidence_node": (65, "Checking sample size"),
              "broaden_search_node": (25, "Broadening the search"),
              "analyze_batch_node": (76, "Extracting skills"),
              "aggregate_evidence_node": (90, "Interpreting measured results"),
              "generate_brief_node": (100, "Brief ready")}
    stage.progress(2, text="Starting research")
    def update(name, change):
        nonlocal batches
        if signal.is_set():
            st.stop()
        percent, label = stages.get(name, (15, "Checking request"))
        if name == "analyze_batch_node":
            batches += 1
            label = f"Processed {batches} skill batches"
        stage.progress(percent, text=f"{label} · {monotonic()-started:.0f}s elapsed")
        if "http_requests_used" in change:
            detail.caption(f"Search budget used: {change['http_requests_used']} / {MAX_HTTP_REQUESTS}")
        if "deduped_postings" in change:
            detail.caption(f"{len(change['deduped_postings'])} unique relevant postings")
    try:
        return run_scout(request, progress=update, **kwargs)
    except Exception as exc:
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            st.error("The model timed out. Check that the local server is running and try a smaller search.")
        elif isinstance(exc, ValueError) and "install_local" in str(exc):
            st.error("Install the local model with python scripts/install_local.py before running research.")
        else:
            st.error(f"Research stopped ({type(exc).__name__}). Check the model and provider settings.")
        st.stop()


def start_run(request: str):
    st.session_state.graph_result = None
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.request_text = request
    st.session_state.pending_interrupt = None

    st.session_state.graph_result = research(
        request, preferences=saved.model_dump() if use_defaults else {},
        thread_id=st.session_state.thread_id,
    )

    interrupts = st.session_state.graph_result.get("__interrupt__", [])
    st.session_state.pending_interrupt = (
        get_interrupt_value(interrupts[0]) if interrupts else None
    )


def resume_run(payload):
    st.session_state.graph_result = research(
        "",
        thread_id=st.session_state.thread_id,
        resume=payload,
    )

    interrupts = st.session_state.graph_result.get("__interrupt__", [])
    st.session_state.pending_interrupt = (
        get_interrupt_value(interrupts[0]) if interrupts else None
    )


saved = stored_preferences()
active_defaults = saved.model_dump(exclude_defaults=True)
with st.form("research_request"):
    request = st.text_input(
        "Hiring request",
        value=st.session_state.request_text,
        placeholder="Data Analyst, Bangalore",
    )
    use_defaults = False
    if active_defaults:
        use_defaults = st.checkbox("Use saved defaults", value=True)
        st.caption(" · ".join(f"{k.replace('_', ' ').title()} = {v}" for k, v in active_defaults.items()))
    submitted = st.form_submit_button(
        "Run market research",
        type="primary",
    )

if submitted:
    if not request.strip():
        st.error("Enter a hiring request first.")
    else:
        with st.spinner("Researching the talent market..."):
            try:
                start_run(request.strip())
            except Exception as exc:
                st.error(f"Research failed ({type(exc).__name__}). Check API settings or use OFFLINE_MODE=true.")
                st.stop()
        st.rerun()


pending = st.session_state.pending_interrupt

if pending:
    interrupt_type = pending.get("type")

    if interrupt_type == "clarification":
        st.subheader("Clarification required")
        questions = pending.get("questions", [])

        with st.form("clarification_form"):
            answers = {}
            for index, question in enumerate(questions):
                answers[question] = st.text_input(
                    question,
                    key=f"clarification_{st.session_state.thread_id}_{index}",
                )

            submitted_answers = st.form_submit_button("Submit answers")

        if submitted_answers:
            payload = {
                "answers": {
                    question: answer
                    for question, answer in answers.items()
                    if answer.strip()
                }
            }

            with st.spinner("Resuming research..."):
                resume_run(payload)
            st.rerun()
        if st.button("Discard request"):
            st.session_state.pending_interrupt = None
            st.session_state.graph_result = None
            st.rerun()

    elif interrupt_type == "plan_approval":
        st.subheader("Search plan approval")
        plan = pending["plan"]
        titles = st.text_input("Search titles (comma separated)", ", ".join(plan["title_variants"]))
        days = st.number_input("Days back", 1, 365, plan["days_back"])

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Approve plan", type="primary"):
                with st.spinner("Continuing search..."):
                    variants = [title.strip() for title in titles.split(",") if title.strip()]
                    if not 1 <= len(variants) <= 5:
                        st.error("Enter one to five titles.")
                        st.stop()
                    resume_run({"approved": True, "edits": {"title_variants": variants, "days_back": days}})
                st.rerun()

        with col2:
            if st.button("Reject plan"):
                st.session_state.pending_interrupt = None
                st.session_state.graph_result = None
                st.warning(
                    "The search plan was rejected. Start a new request "
                    "to create another research run."
                )


result = st.session_state.graph_result

if result and not result.get("__interrupt__"):
    if result.get("skip_reason"):
        st.warning(result["skip_reason"])
        st.stop()
    brief = result.get("market_brief")

    if brief is not None:
        st.divider()
        st.header("Market brief")

        col1, col2, col3 = st.columns(3)
        col1.metric("Relevant postings", brief.total_postings)
        col2.metric("Recent postings (7 days)", brief.recent_postings_7d)
        col3.metric("Hiring outlook", "Unverified" if brief.outlook_provisional else brief.hiring_outlook)
        if brief.outlook_provisional:
            st.warning(f"{brief.hiring_outlook} is a default label only. {brief.hiring_outlook_reason}")

        st.write(brief.summary)
        if not brief.outlook_provisional:
            st.caption(brief.hiring_outlook_reason)

        notes = brief.run_notes
        c = brief.compensation
        if not brief.total_postings:
            st.info("Check the role, location and saved filters before trying again.")
        elif c.usable_full_time_count < 5 or c.usable_full_time_pct < 20:
            st.warning(f"Only {c.usable_full_time_count} of {brief.total_postings} listings have comparable "
                       "full-time pay. Verify the range before setting a budget.")
        a, b, d, e = st.columns(4)
        a.metric("Advertised pay", f"{c.disclosure_pct:.1f}%")
        b.metric("Usable full-time pay", f"{c.usable_full_time_pct:.1f}%")
        d.metric("Search plans", notes.search_attempts)
        e.metric("Simulated requests" if OFFLINE_MODE else "HTTP requests",
                 f"{notes.http_requests_used} / {MAX_HTTP_REQUESTS}")

        def ranking(title, rows, field, color):
            st.subheader(title)
            if not rows:
                st.info("No supporting postings available.")
                return
            frame = pd.DataFrame([{"Name": getattr(item, field), "Postings": item.posting_count}
                                  for item in rows[:10]])
            chart = alt.Chart(frame).mark_bar(color=color, cornerRadiusEnd=4).encode(
                y=alt.Y("Name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
                x=alt.X("Postings:Q", axis=alt.Axis(tickMinStep=1)),
                tooltip=["Name", "Postings"]).properties(height=240)
            st.altair_chart(chart, width="stretch")

        left, right = st.columns(2)
        with left:
            ranking("Hiring employers", brief.top_employers, "employer", "#177A77")
        with right:
            ranking("Most requested skills", brief.top_skills, "skill", "#4261B8")

        st.subheader(f"Annual compensation in {c.currency}")
        bands = [("Minimum", c.min_salary_distribution), ("Midpoint", c.midpoint_distribution),
                 ("Maximum", c.max_salary_distribution)]
        if c.midpoint_distribution:
            frame = pd.DataFrame([{"Range": name, "P25": v.p25, "Median": v.median, "P75": v.p75}
                                  for name, v in bands if v])
            base = alt.Chart(frame).encode(y=alt.Y("Range:N", sort=None, title=None),
                                          tooltip=["Range", "P25", "Median", "P75"])
            bars = base.mark_rule(strokeWidth=12, color="#89CEC2").encode(
                x=alt.X("P25:Q", scale=alt.Scale(zero=False), title=c.currency), x2="P75:Q")
            dots = base.mark_point(filled=True, size=120, color="#133961").encode(x="Median:Q")
            st.altair_chart((bars + dots).properties(height=126), width="stretch")
            st.caption("Bars span the middle 50%. Dots mark medians.")
            st.dataframe(frame, hide_index=True, width="stretch")
        else:
            st.info("Insufficient comparable ranges to recommend pay.")
        st.caption(c.methodology_note)
        if c.fx_sources:
            st.caption(f"{', '.join(c.fx_sources)} / {c.fx_conversion_date_range}")

        with st.expander("Sources, search history and evidence", expanded=True):
            if notes.source_counts:
                st.dataframe([{"Source": source, **counts} for source, counts in notes.source_counts.items()],
                             hide_index=True, width="stretch")
            if notes.search_history:
                st.dataframe(notes.search_history, hide_index=True, width="stretch")
            for scope, refs in notes.comparison_sources.items():
                st.caption(f"{len(refs)} {scope} listings excluded from local numbers.")
            if brief.sources:
                st.dataframe([{"Employer": p.company, "Role": p.title, "Location": p.location,
                               "Source": p.source, "Link": str(p.url)} for p in result["deduped_postings"]],
                             column_config={"Link": st.column_config.LinkColumn(display_text="View posting")},
                             hide_index=True, width="stretch")
                if any(r.source == "jobicy" for r in brief.sources):
                    st.caption("Remote listings via [Jobicy](https://jobicy.com/)")
                if any(r.source == "himalayas" for r in brief.sources):
                    st.caption("Remote listings via [Himalayas](https://himalayas.app/)")

        st.subheader("Evidence-backed insights")
        for insight in brief.insights:
            with st.expander(insight.claim):
                st.write(f"Confidence: {insight.confidence}")
                st.write(f"Supporting postings: {insight.supporting_posting_count}")
                if insight.caveat:
                    st.caption(insight.caveat)
                for reference in insight.evidence:
                    st.markdown(
                        f"- [{reference.posting_id}]({reference.url}) "
                        f"— {reference.source}"
                    )

        st.subheader("Recommendations")
        st.write(
            f"**Suggested title:** "
            f"{brief.recommendations.suggested_job_title}"
        )
        st.write(brief.recommendations.rationale)
        if brief.recommendations.suggested_salary_band:
            st.write(brief.recommendations.suggested_salary_band)
        if brief.recommendations.recommended_skills:
            st.write(
                ", ".join(brief.recommendations.recommended_skills)
            )

        st.subheader("Run notes and limitations")
        st.json(brief.run_notes.model_dump(mode="json"))

        json_content = render_brief_json(brief)
        markdown_content = render_brief_markdown(brief)


        st.download_button(
            "Download JSON brief",
            data=json_content,
            file_name="brief.json",
            mime="application/json",
        )
        st.download_button(
            "Download Markdown brief",
            data=markdown_content,
            file_name="brief.md",
            mime="text/markdown",
        )

        with st.expander("Full structured brief"):
            st.json(brief.model_dump(mode="json"))


with st.sidebar:
    st.header("Research defaults")
    st.caption("Optional settings for this desktop. Explicit requests take priority. Saved values are shared by sessions on this computer.")
    prefs = stored_preferences()
    revision = st.session_state.get("defaults_revision", 0)
    with st.form("defaults"):
        location = st.text_area("Default location", value=prefs.location, max_chars=100, height=80, key=f"location_{revision}")
        values = {"location": location}
        for key, label, options in [
            ("currency", "Currency", ["auto", "INR", "USD", "EUR", "GBP", "AUD", "CAD", "SGD", "CHF"]),
            ("work_mode", "Work mode", ["any", "remote", "hybrid", "onsite"]),
            ("employment_type", "Employment", ["any", "full_time", "part_time", "contract"]),
            ("scope", "Widest comparison area", ["local", "nearby", "region"]),
        ]:
            values[key] = st.selectbox(label, options, index=options.index(getattr(prefs, key)), key=f"default_{key}_{revision}")
        if st.form_submit_button("Save on this computer"):
            stored_preferences("save", values)
            st.success("Saved for the next request.")
    if st.button("Clear saved defaults"):
        stored_preferences("clear")
        st.session_state.defaults_revision = revision + 1
        st.rerun()
