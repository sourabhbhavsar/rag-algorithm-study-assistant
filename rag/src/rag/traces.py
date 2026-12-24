"""Read the traces that `ask` and `answer_eval` leave behind.

    python -m rag.traces                      # the 10 most recent requests, one line each
    python -m rag.traces --id 3fa9            # one trace as a tree (the id may be shortened)
    python -m rag.traces --id 3fa9 --full     # ...with the exact prompt and the model's raw answer
    python -m rag.traces --question-id q51    # every trace for one eval question
    python -m rag.traces --grep hash          # traces whose question or answer contains the text
    python -m rag.traces --slowest 5          # the slowest requests
    python -m rag.traces --stats              # time per step (p50, p95, max) and token totals
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

from rag.tracing import DEFAULT_TRACES, read_traces

SHOWN_ATTRIBUTES = ("method", "text", "k", "pool", "candidates", "chunk_ids", "scores", "from_rank", "cited",
                    "invalid_citations", "abstained", "cited_chunks", "model", "prompt_tokens", "output_tokens",
                    "total_ms", "prompt_chars", "dimensions", "answer_format", "format_error", "fully_verified",
                    "fabricated_quotes", "near_misses", "claim_status",
                    "verification_reason", "max_retries", "sufficient", "rounds", "queries", "reason", "skipped",
                    "cache_hit", "original_total_ms")
FULL_ATTRIBUTES = ("messages", "output")


def find(traces: list[dict], trace_id: str) -> dict | None:
    matches = [t for t in traces if t["trace_id"].startswith(trace_id)]
    return matches[0] if len(matches) == 1 else None


def span_named(trace: dict, name: str) -> dict | None:
    return next((s for s in trace["spans"] if s["name"] == name), None)


def answer_of(trace: dict) -> str:
    generate = span_named(trace, "generate")
    return (generate or {}).get("attributes", {}).get("output", "")


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value that at least p percent of the values do not exceed."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def span_stats(traces: list[dict]) -> dict[str, dict]:
    """Per step name: how many times it ran and its p50, p95 and max duration in milliseconds."""
    durations: dict[str, list[float]] = defaultdict(list)
    for t in traces:
        for s in t["spans"]:
            durations[s["name"]].append(s["duration_ms"])
    return {name: {"n": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95), "max": max(v)}
            for name, v in durations.items()}


def token_totals(traces: list[dict]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "output_tokens": 0}
    for t in traces:
        generate = span_named(t, "generate")
        for key in totals:
            totals[key] += int((generate or {}).get("attributes", {}).get(key) or 0)
    return totals


def one_line(trace: dict) -> str:
    when = time.strftime("%m-%d %H:%M:%S", time.localtime(trace["started"]))
    tags = trace["tags"]
    verify = span_named(trace, "verify")
    flag = ""
    if verify:
        attrs = verify["attributes"]
        flag = "ABSTAIN" if attrs.get("abstained") else f"cites {attrs.get('cited')}"
        if attrs.get("invalid_citations"):
            flag += " INVALID"
    if any(s["error"] for s in trace["spans"]):
        flag += " ERROR"
    qid = tags.get("question_id", "")
    return (f"{trace['trace_id'][:8]}  {when}  {trace['duration_ms'] / 1000:>6.1f}s  {tags.get('mode', ''):<11}"
            f"{qid:<5} {flag:<14} {tags.get('question', '')[:60]}")


def short(value) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= 110 else text[:107] + "..."


def render_tree(trace: dict, full: bool = False) -> str:
    tags = {k: v for k, v in trace["tags"].items() if k not in ("question", "setup_config")}   # the full setup is in the file
    lines = [f"trace {trace['trace_id']}   {trace['duration_ms']:.0f} ms", f"question: {trace['tags'].get('question')}",
             "tags: " + ", ".join(f"{k}={v}" for k, v in tags.items()), ""]
    children: dict[str | None, list[dict]] = defaultdict(list)
    for s in trace["spans"]:
        children[s["parent_id"]].append(s)

    def walk(parent: str | None, depth: int) -> None:
        for s in children[parent]:
            lines.append(f"{'  ' * depth}{s['name']:<14} {s['duration_ms']:>9.1f} ms" + (f"   ERROR {s['error']}" if s["error"] else ""))
            for key in SHOWN_ATTRIBUTES:
                if key in s["attributes"] and s["attributes"][key] not in (None, []):
                    lines.append(f"{'  ' * depth}  {key}: {short(s['attributes'][key])}")
            if full:
                for key in FULL_ATTRIBUTES:
                    if key in s["attributes"]:
                        value = s["attributes"][key]
                        if key == "messages":
                            value = "\n".join(f"--- {m['role']} ---\n{m['content']}" for m in value)
                        lines.append(f"{'  ' * depth}  {key}:\n{value}")
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return "\n".join(lines)


def stats_report(traces: list[dict]) -> str:
    stats = span_stats(traces)
    lines = [f"{len(traces)} traces", "", f"{'step':<14}{'runs':>6}{'p50 ms':>10}{'p95 ms':>10}{'max ms':>10}"]
    for name, s in stats.items():
        lines.append(f"{name:<14}{s['n']:>6}{s['p50']:>10.1f}{s['p95']:>10.1f}{s['max']:>10.1f}")
    totals = token_totals(traces)
    lines += ["", f"tokens: {totals['prompt_tokens']} in the prompts, {totals['output_tokens']} generated"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=str(DEFAULT_TRACES))
    ap.add_argument("--id")
    ap.add_argument("--full", action="store_true", help="with --id: also print the exact prompt and raw answer")
    ap.add_argument("--question-id")
    ap.add_argument("--grep")
    ap.add_argument("--slowest", type=int)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--last", type=int, default=10)
    args = ap.parse_args(argv)

    traces = read_traces(Path(args.file))
    if not traces:
        print(f"no traces in {args.file}: run `python -m rag.ask \"...\"` first")
        return 1
    if args.id:
        trace = find(traces, args.id)
        if trace is None:
            print(f"no single trace starts with {args.id!r}")
            return 1
        print(render_tree(trace, args.full))
        return 0
    if args.question_id:
        traces = [t for t in traces if t["tags"].get("question_id") == args.question_id]
    if args.grep:
        needle = args.grep.lower()
        traces = [t for t in traces if needle in t["tags"].get("question", "").lower() or needle in answer_of(t).lower()]
    if args.stats:
        print(stats_report(traces))
        return 0
    if args.slowest:
        traces = sorted(traces, key=lambda t: -t["duration_ms"])[:args.slowest]
    else:
        traces = traces[-args.last:]
    print("\n".join(one_line(t) for t in traces) or "no matching traces")
    return 0


if __name__ == "__main__":
    sys.exit(main())
