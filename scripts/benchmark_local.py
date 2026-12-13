"""Measure real CPU inference and aggregation on the 250-row synthetic fixture."""
import json
import os
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import psutil

os.environ.update(OFFLINE_MODE="true", LOCAL_ON_FIXTURES="true", LLM_PROVIDER="local",
                  LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")

from scout.config import FIXTURES_DIR, MAX_CONCURRENCY
from scout.nodes.analyzer import analyze_batch_node, fan_out_batches
from scout.nodes.aggregator import aggregate_evidence_node
from scout.nodes.normalizer import normalize_filter_dedupe_node
from scout.state import ParsedIntent


def benchmark(size, raw):
    process = psutil.Process()
    peak = [0]
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            rss = 0
            for child in [process, *process.children(recursive=True)]:
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak[0] = max(peak[0], rss)
            stop.wait(.25)

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    start = time.perf_counter()
    try:
        state = dict(raw_postings=raw[:size], parsed_intent=ParsedIntent(
            role="Data Analyst", location="Bangalore", target_currency="INR", is_ambiguous=False))
        state.update(normalize_filter_dedupe_node(state))
        tasks = fan_out_batches(state)
        with ThreadPoolExecutor(MAX_CONCURRENCY) as pool:
            batches = [r["batch_results"][0] for r in pool.map(analyze_batch_node, [t.arg for t in tasks])]
        state["batch_results"] = batches
        facts = aggregate_evidence_node(state)["aggregated_facts"]
        expected = {r["id"]: set(r["description"].split("skills include ")[1].split(". ")[0].split(", "))
                    for r in raw[:size]}
        found = {k: set(v) for b in batches for k, v in b.extracted_skills.items()}
        assert expected.keys() == found.keys() and facts["total_postings"] == size
        return dict(postings=size, batches=len(tasks), seconds=round(time.perf_counter()-start, 2),
                    peak_rss_mib=round(peak[0]/2**20), failed_batches=sum(bool(b.analysis_errors) for b in batches),
                    extra=sorted(set().union(*(found[k] - expected[k] for k in expected))),
                    missing=sorted(set().union(*(expected[k] - found[k] for k in expected))),
                    exact_skill_sets=sum(found[k] == expected[k] for k in expected))
    finally:
        stop.set()
        worker.join()


if __name__ == "__main__":
    data = json.loads((FIXTURES_DIR / "large_250_postings.json").read_text())["results"]
    Path("outputs").mkdir(exist_ok=True)
    results = []
    for size in (50, 100, 250):
        results.append(benchmark(size, data))
        print(results[-1], flush=True)
        Path("outputs/benchmark.json").write_text(json.dumps(results, indent=2))
