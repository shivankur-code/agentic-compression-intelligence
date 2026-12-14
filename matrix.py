"""Full-schema E8-E12 experiments. Run the same CLI beside vLLM or over a tunnel."""

import argparse
from contextlib import ExitStack
import hashlib
import http.client
import json
import math
from pathlib import Path
import platform
import random
import threading
import urllib.parse
import urllib.request

import aci
import sweep


class Transport:
    """Give each worker its own connection; never retry a failed POST implicitly."""

    def __init__(self, url, reuse):
        self.root = urllib.parse.urlsplit(url)
        self.reuse = reuse
        self.local = threading.local()
        self.connections = []
        self.requests = []

    def close(self):
        for conn in self.connections:
            conn.close()

    def __call__(self, payload):
        conn = getattr(self.local, "connection", None)
        if conn is None:
            factory = (http.client.HTTPSConnection if self.root.scheme == "https"
                       else http.client.HTTPConnection)
            conn = factory(self.root.hostname, self.root.port, timeout=90)
            self.local.connection = conn
            self.connections.append(conn)
        fresh = conn.sock is None
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                         {"Content-Type": "application/json",
                          "Connection": "keep-alive" if self.reuse else "close"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"Completion HTTP status {response.status}")
            data = json.load(response, object_pairs_hook=aci.unique_object)
            if data.get("model") != payload["model"]:
                raise ValueError("Completion came from an unexpected model")
            usage = data["usage"]
            prompt, generated = usage["prompt_tokens"], usage["completion_tokens"]
            if (type(prompt) is not int or type(generated) is not int or prompt <= 0
                    or generated < 0 or prompt + generated != usage["total_tokens"]):
                raise ValueError("Inconsistent token usage")
            self.requests.append((fresh, prompt, generated, len(payload["messages"]) == 2))
            return data
        finally:
            if not self.reuse:
                conn.close()


def ledger_case(case, rows, seed):
    if not rows:
        return case
    rng = random.Random(f'{seed}:{case["id"]}')
    target = int(case["sku"][1:])
    codes = rng.sample(range(999999), rows - 1)
    entries = [f"A{code + (code >= target):06},{rng.randint(100, 299970)}" for code in codes]
    entries.insert(rng.randrange(rows), f'{case["sku"]},{case["budget"]}')
    return dict(case, ledger="\n".join(entries))


def calibrate(url, model, case, seed, target):
    """Find the nearest ledger size with the server's actual chat tokenizer."""
    if target == 0:
        return 0
    low, high = 1, target // 5
    best = None
    while low <= high:
        rows = (low + high) // 2
        messages = aci.initial_messages(ledger_case(case, rows, seed))
        request = urllib.request.Request(
            url + "/tokenize", data=json.dumps(dict(model=model, messages=messages,
                                                    add_generation_prompt=True)).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            count = json.load(response)["count"]
        if type(count) is not int or count < 1:
            raise ValueError("Invalid tokenizer response")
        candidate = (abs(count - target), rows)
        if best is None or candidate < best:
            best = candidate
        if count < target:
            low = rows + 1
        else:
            high = rows - 1
    if best[0] > target * .05:
        raise ValueError(f"Cannot calibrate {target} prompt tokens within 5%")
    return best[1]


def server_metrics(before, after, calls):
    means = {}
    for key in before:
        if not key.endswith("_count"):
            continue
        name = key[:-6]
        total = name + "_sum"
        if key not in after or total not in before or total not in after:
            continue
        count = after[key] - before[key]
        seconds = after[total] - before[total]
        if count < 0 or seconds < 0:
            raise ValueError(f"Counter reset: {name}")
        if name == "vllm:e2e_request_latency_seconds" and count != calls:
            raise ValueError(f"Shared or incomplete worker: {count} requests vs {calls} calls")
        if count:
            means[name] = seconds / count
    if "vllm:e2e_request_latency_seconds" not in means:
        raise ValueError("Missing server latency counters")
    return means


def measure(args, cases, level, reuse, target, warmup=False):
    with ExitStack() as stack:
        transport = Transport(args.url, reuse)
        stack.callback(transport.close)
        complete = aci.endpoint(args.url, args.model, 90, full_schema=True, transport=transport)
        before = sweep.server_counts(args.url) if not warmup else None
        metrics, runs = sweep.window(cases, complete, level, args.rate,
                                     arrivals=None if warmup else args.arrivals,
                                     normalize=True, enforce_policy=True)
        if warmup:
            return
        means = server_metrics(before, sweep.server_counts(args.url), metrics["calls"])
        first = [p for _, p, _, initial in transport.requests if initial]
        if len(first) != len(cases) or (target and any(abs(p - target) > .05 * target for p in first)):
            raise ValueError(f"First prompt range {min(first)}..{max(first)} outside target {target}")
        fresh = sum(t[0] for t in transport.requests)
        if reuse and fresh == metrics["calls"]:
            raise ValueError("Server closed every persistent connection")
        metrics.update(connections=fresh, first_prompt_range=[min(first), max(first)],
                       prompt_tokens=sum(t[1] for t in transport.requests),
                       completion_tokens=sum(t[2] for t in transport.requests),
                       server_means=means,
                       client_residual_seconds=metrics["mean_request_seconds"] -
                       means["vllm:e2e_request_latency_seconds"])
        return metrics, runs


def run(args):
    with urllib.request.urlopen(args.url + "/v1/models", timeout=15) as response:
        models = json.load(response)["data"]
    if len(models) != 1 or models[0]["id"] != args.model:
        raise ValueError("Expected one dedicated worker serving the requested model")
    required = max(256, max(args.contexts)) * 1.05 + 1024
    if models[0]["max_model_len"] < required:
        raise ValueError(f"Increase max-model-len to at least {math.ceil(required)} for turn headroom")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in ("out", "url")}
    config.update(python=platform.python_version(), system=platform.system(),
                  max_model_len=models[0]["max_model_len"],
                  code_sha256={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                               for f in (aci.__file__, sweep.__file__, __file__)})
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    results = {}
    source = list(aci.cases(args.cases, args.seed))
    for target in args.contexts:
        rows = calibrate(args.url, args.model, source[0], args.seed, target)
        cases = [ledger_case(c, rows, args.seed) for c in source]
        warm = [ledger_case(c, rows, args.seed + 1) for c in aci.cases(6, args.seed + 1)]
        data = json.dumps(cases, separators=(",", ":")).encode()
        (args.out / f"cases-{target}.json").write_bytes(data)
        for level in args.levels:
            measure(args, warm, level, True, target, warmup=True)
            for rep in range(args.repeats):
                for mode in (args.transport if rep % 2 == 0 else reversed(args.transport)):
                    key = f"ctx{target}-c{level}-{mode}-r{rep + 1}"
                    metrics, runs = measure(args, cases, level, mode == "pooled", target)
                    metrics["cases_sha256"] = hashlib.sha256(data).hexdigest()
                    with (args.out / (key + ".jsonl")).open("x", encoding="utf-8") as stream:
                        for case, result in zip(cases, runs):
                            stream.write(json.dumps(dict(id=case["id"], run=result)) + "\n")
                    results[key] = metrics
                    print(key, metrics["successes"], "successes", metrics["connections"],
                          "connections", flush=True)
    text = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="Operator-recorded checkpoint revision")
    parser.add_argument("--placement", choices=["colocated", "remote"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--cases", type=int, default=60)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--contexts", type=int, nargs="+", default=[0])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--transport", choices=["fresh", "pooled"], nargs="+", default=["pooled"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--arrivals", type=float, help="Scheduled workflows/second; omit for closed loop")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    root = urllib.parse.urlsplit(args.url)
    if (root.scheme not in ("http", "https") or not root.hostname or root.username is not None
            or root.path or root.query or root.fragment):
        parser.error("Use a server root URL without credentials, path or query")
    if min(args.cases, args.repeats, *args.levels) < 1 or max(args.levels) > args.cases:
        parser.error("Require positive cases, repeats and levels; levels cannot exceed cases")
    if any(x != 0 and not 256 <= x <= 16384 for x in args.contexts):
        parser.error("Use 0 for the original prompt or 256..16384 for ledger token targets")
    if any(len(set(xs)) != len(xs) for xs in (args.levels, args.contexts, args.transport)):
        parser.error("Duplicate levels, contexts or transport modes")
    if any(not math.isfinite(x) or x <= 0 for x in (args.rate, args.arrivals) if x is not None):
        parser.error("Hourly rate and arrivals must be finite and positive")
    run(args)
