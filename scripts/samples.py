"""Run both scenarios using the configured data source and save separate briefs."""
from uuid import uuid4

from scout.config import OFFLINE_MODE, SAMPLES_DIR
from scout.graph import run_scout
from scout.utils.renderer import export_brief


def main():
    for folder, request in (("clear", "Data Analyst, Bangalore"), ("ambiguous", "Engineer, Texas")):
        thread = uuid4().hex
        result = run_scout(request, thread_id=thread)
        if folder == "ambiguous":
            pause = result["__interrupt__"][0].value
            assert pause["type"] == "clarification"
            values = {"role": "Backend Engineer", "location": "Austin"}
            answers = {q: values[result["question_fields"][q]] for q in pause["questions"]}
            result = run_scout("", thread_id=thread, resume={"answers": answers})
        if result.get("__interrupt__"):
            raise RuntimeError("Disable optional approval for this sample script.")
        brief = result["market_brief"]
        if not brief.total_postings:
            raise RuntimeError("No evidence. Check credentials, availability and search scope.")
        destination = SAMPLES_DIR / ("synthetic" if OFFLINE_MODE else "live") / folder
        export_brief(brief, destination)
        print(folder, brief.role, brief.location, brief.total_postings, destination)


if __name__ == "__main__":
    main()
