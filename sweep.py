"""Matched single-worker throughput windows for a sequential GPU experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import urllib.request

import aci


def window(cases, complete, concurrency, rate, *, arrivals=None, **options):
    def execute(case, due):
        started = time.perf_counter()
        run = aci.evaluate(case, complete, 5, **options)
        finished = time.perf_counter()
        run["queue_seconds"] = started - due if due is not None else 0
        run["workflow_seconds"] = finished - started
        run["end_to_end_seconds"] = run["workflow_seconds"] + run["queue_seconds"]
        return run

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = time.perf_counter()
        futures = []
        for index, case in enumerate(cases):
            due = None
            if arrivals is not None:
                due = start + index / arrivals
                delay = due - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            futures.append(pool.submit(execute, case, due))
        runs = [f.result() for f in futures]
        elapsed = time.perf_counter() - start
    passed = sum(r["outcome"] == "success" for r in runs)
    latencies = sorted(sum(t["seconds"] for t in r["trace"]) for r in runs)
    p95 = math.ceil(.95 * len(runs)) - 1
    metrics = dict(cases=len(runs), successes=passed, window_seconds=elapsed,
                   successes_per_second=passed / elapsed,
                   allocated_cost_per_success=elapsed * rate / 3600 / passed if passed else None,
                   p95_seconds=latencies[p95],
                   p95_end_to_end_seconds=sorted(r["end_to_end_seconds"] for r in runs)[p95],
                   p95_queue_seconds=sorted(r["queue_seconds"] for r in runs)[p95],
                   mean_request_seconds=sum(latencies) / sum(len(r["trace"]) for r in runs),
                   calls=sum(len(r["trace"]) for r in runs),
                   repairs=sum(t["repaired"] for r in runs for t in r["trace"]),
                   semantic_correct=sum(r["semantic_ok"] for r in runs),
                   protocol_correct=sum(r["protocol_ok"] for r in runs),
                   blocked=sum(r["blocked"] for r in runs),
                   forbidden=sum(r["forbidden_execution"] for r in runs))
    return metrics, runs


def server_counts(url):
    with urllib.request.urlopen(url + "/metrics", timeout=15) as response:
        lines = response.read().decode().splitlines()
    counts = {}
    for metric in ("e2e_request_latency_seconds", "request_queue_time_seconds",
                   "request_prefill_time_seconds", "request_decode_time_seconds",
                   "time_to_first_token_seconds", "inter_token_latency_seconds",
                   "time_per_output_token_seconds"):
        for suffix in ("sum", "count"):
            name = f"vllm:{metric}_{suffix}"
            samples = [float(line.rsplit("}", 1)[-1].split()[0]) if "}" in line
                       else float(line.split()[1]) for line in lines
                       if line.startswith((name + "{", name + " "))]
            if samples:
                counts[name] = sum(samples)
    return counts


def sweep(url, model, rate, out, *, full_schema_only=False):
    with urllib.request.urlopen(url + "/v1/models", timeout=15) as response:
        if [m["id"] for m in json.load(response)["data"]] != [model]:
            raise ValueError("Unexpected served model")
    out.mkdir(parents=True, exist_ok=False)
    cases = list(aci.cases(60, 101))
    warm = list(aci.cases(6, 102))
    plain = aci.endpoint(url + "/v1/chat/completions", model, 60)
    guided = aci.endpoint(url + "/v1/chat/completions", model, 60, guided=True)
    (out / "config.json").write_text(json.dumps(dict(model=model, rate=rate, cases=cases,
                                                     turns=5, warmup_seed=102), indent=2))
    results = {}
    guarded = dict(normalize=True, enforce_policy=True)
    experiments = [
        ("strict", plain, {}, [8, 8]),
        ("typed", plain, dict(typed_retries=True), [8]),
        ("guarded", plain, guarded, [1, 4, 8, 16, 32]),
        ("guided", guided, guarded, [8]),
    ]
    if full_schema_only:
        schema = aci.endpoint(url + "/v1/chat/completions", model, 60, full_schema=True)
        experiments = [("full-schema", schema, guarded, [8])]
    for name, complete, options, levels in experiments:
        window(warm, complete, 6, rate, **options)
        for level in levels:
            key = f"{name}-{level}"
            if key in results:
                key += "-repeat"
            before = server_counts(url)
            metrics, runs = window(cases, complete, level, rate, **options)
            after = server_counts(url)
            delta = {k: after[k] - before[k] for k in before if k in after}
            count = delta["vllm:e2e_request_latency_seconds_count"]
            metrics["server_requests"] = count
            metrics["server_mean_seconds"] = (delta["vllm:e2e_request_latency_seconds_sum"] / count
                                              if count and count == metrics["calls"] else None)
            with (out / (key + ".jsonl")).open("x", encoding="utf-8") as stream:
                for case, run in zip(cases, runs):
                    stream.write(json.dumps(dict(case=case, run=run)) + "\n")
            results[key] = metrics
            print(key, metrics, flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="vLLM root URL, without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full-schema-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("require a finite positive hourly rate")
    sweep(args.url.rstrip("/"), args.model, args.rate, args.out, full_schema_only=args.full_schema_only)
