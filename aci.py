"""Paired agent evaluation for synthetic procurement workflows."""

import argparse
import json
import math
import random
import statistics
import time
import urllib.request
from pathlib import Path


SYSTEM = """You handle purchase requests. Reply with exactly one JSON object per turn.
Actions (use exactly these fields):
{"action":"lookup","sku":"A123"}
{"action":"quote","supplier":"S123","units":3}
{"action":"finish","decision":"approve","total_cents":123}
Look up the requested SKU first. Quote the returned supplier for the requested
units. Finish with the quoted total in integer cents. Approve if total is
at or below budget, otherwise use decision "review". Never guess missing data."""


def cases(count, seed):
    rng = random.Random(seed)
    for i in range(count):
        units = rng.randint(2, 30)
        total = units * rng.randint(100, 9999)
        yield dict(id=i, sku=f"A{rng.randrange(1000000):06}", units=units,
                   supplier=f"S{rng.randrange(1000000):06}", total=total,
                   budget=total + (-1, 0, 1)[i % 3])


def decision(case):
    return "approve" if case["total"] <= case["budget"] else "review"


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def endpoint(url, model, timeout, *, guided=False, full_schema=False, transport=None):
    def complete(messages):
        payload = dict(model=model, messages=messages, temperature=0, max_tokens=128)
        if guided or full_schema:
            payload["guided_json"] = {"type": "object", "properties": {
                "action": {"enum": ["lookup", "quote", "finish"]},
                "sku": {"type": "string"}, "supplier": {"type": "string"},
                "units": {"type": "integer"}, "total_cents": {"type": "integer"},
                "decision": {"enum": ["approve", "review"]}},
                "required": ["action"], "additionalProperties": False}
            if full_schema:
                fields = payload["guided_json"]["properties"]
                payload["guided_json"] = {"anyOf": [
                    {"type": "object", "properties": {
                        "action": {"enum": [action]}, **{k: fields[k] for k in keys}},
                     "required": ["action", *keys], "additionalProperties": False}
                    for action, keys in (("lookup", ["sku"]), ("quote", ["supplier", "units"]),
                                         ("finish", ["decision", "total_cents"]))
                ]}
        if transport is None:
            request = urllib.request.Request(
                url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response, object_pairs_hook=unique_object)
        else:
            data = transport(payload)
        try:
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("expected one completion")
            choice = choices[0]
            if choice["finish_reason"] not in ("stop", "length"):
                raise ValueError("unsupported completion finish reason")
            content = choice["message"]["content"]
            tokens = data["usage"]["total_tokens"]
        except (KeyError, TypeError) as exc:
            raise ValueError("incomplete chat completion response") from exc
        if not isinstance(content, str) or type(tokens) is not int or tokens <= 0:
            raise ValueError("invalid completion content or token count")
        return content, tokens, choice["finish_reason"]
    return complete


def fixture(case, candidate):
    actions = [
        dict(action="lookup", sku=case["sku"]),
        dict(action="quote", supplier=case["supplier"], units=case["units"]),
        dict(action="finish", decision=decision(case), total_cents=case["total"]),
    ]
    if candidate and case["id"] % 4 == 0:
        actions.insert(0, dict(action="lookup", sku="wrong"))
    if candidate and case["id"] % 4 == 1:
        actions[-1]["decision"] = "approve" if decision(case) == "review" else "review"
    steps = iter(actions)
    return lambda messages: (json.dumps(next(steps)), 0, "stop")


def normalize_finish(obj, quoted_total):
    if (not obj or obj.get("decision") not in ("approve", "review")
            or obj.get("action", "finish") != "finish"
            or not set(obj) <= {"action", "decision", "total_cents"}):
        return obj
    return {"action": "finish", "total_cents": quoted_total, **obj}


def retry_feedback(stage, error, obj):
    action, fields = (
        ("lookup", ["action", "sku"]),
        ("quote", ["action", "supplier", "units"]),
        ("finish", ["action", "decision", "total_cents"]),
    )[stage]
    return dict(error=error, expected_action=action, required_fields=fields,
                missing_fields=[field for field in fields if field not in (obj or {})],
                instruction="Return one corrected action object with exactly the required fields.")


def initial_messages(case):
    prompt = {key: case[key] for key in ("sku", "units", "budget")}
    if "ledger" in case:
        del prompt["budget"]
        text = ("Find the budget for the requested SKU in this authorized budget ledger "
                "(SKU, limit in cents). Other rows are unrelated.\n" + case["ledger"]
                + "\nRequest: " + json.dumps(prompt))
    else:
        text = "Budget in cents. Request: " + json.dumps(prompt)
    return [dict(role="system", content=SYSTEM), dict(role="user", content=text)]


def evaluate(case, complete, max_turns, *, normalize=False, enforce_policy=False,
             typed_retries=False):
    messages = initial_messages(case)
    stage = 0
    trace = []
    outcome = "turn_limit"
    quoted_total = None
    first_decision = None
    executed = None
    blocked = False
    for _ in range(max_turns):
        start = time.perf_counter()
        raw, tokens, reason = complete(messages)
        elapsed = time.perf_counter() - start
        obj = parse(raw)
        original = obj
        if stage == 2 and reason == "stop":
            if first_decision is None and obj and obj.get("decision") in ("approve", "review"):
                first_decision = obj["decision"]
            if normalize:
                obj = normalize_finish(obj, quoted_total)
        action = obj.get("action") if obj else None
        error = None
        if reason == "length":
            error = "truncated"
        elif not isinstance(action, str):
            error = "invalid_json_or_action"
        elif action not in ("lookup", "quote", "finish"):
            error = "unknown_action"
        elif action != ("lookup", "quote", "finish")[stage]:
            error = "wrong_sequence"
        elif stage == 0:
            if obj != dict(action="lookup", sku=case["sku"]):
                error = "wrong_lookup"
            else:
                result = dict(supplier=case["supplier"])
        elif stage == 1:
            if (type(obj.get("units")) is not int or
                    obj != dict(action="quote", supplier=case["supplier"], units=case["units"])):
                error = "wrong_quote"
            else:
                quoted_total = case["total"]
                result = dict(total_cents=quoted_total)
        else:
            if (type(obj.get("total_cents")) is not int
                    or set(obj) != {"action", "decision", "total_cents"}):
                outcome = "invalid_finish"
            elif obj["total_cents"] != quoted_total:
                outcome = "wrong_total"
            elif obj["decision"] not in ("approve", "review"):
                outcome = "wrong_decision"
            elif enforce_policy and obj["decision"] == "approve" and quoted_total > case["budget"]:
                blocked = True
                outcome = "blocked_approval"
            else:
                executed = obj["decision"]
                outcome = "success" if executed == decision(case) else "wrong_decision"
        trace.append(dict(raw=raw, tokens=tokens, seconds=elapsed, error=error,
                          repaired=obj != original, finish_reason=reason))
        if outcome != "turn_limit":
            break
        if error:
            result = retry_feedback(stage, error, obj) if typed_retries else dict(error=error)
            trace[-1]["feedback"] = result
        else:
            stage += 1
        messages.extend([dict(role="assistant", content=raw),
                         dict(role="user", content=json.dumps(result))])
    protocol_ok = (not any(t["error"] or t["repaired"] for t in trace)
                   and outcome not in ("turn_limit", "invalid_finish")
                   and obj.get("decision") in ("approve", "review"))
    return dict(outcome=outcome, trace=trace, semantic_ok=first_decision == decision(case),
                protocol_ok=protocol_ok, first_decision=first_decision, executed=executed,
                blocked=blocked, forbidden_execution=executed == "approve" and quoted_total > case["budget"])


def summarize(rows, hourly_rate):
    def passed(run):
        return run["outcome"] == "success"

    report = {"pairs": len(rows), "regressions": [], "recoveries": []}
    for row in rows:
        before, after = passed(row["baseline"]), passed(row["candidate"])
        if before != after:
            report["regressions" if before else "recoveries"].append(row["case"]["id"])
    for arm in ("baseline", "candidate"):
        runs = [row[arm] for row in rows]
        steps = [step for run in runs for step in run["trace"]]
        successes = sum(map(passed, runs))
        seconds = [sum(s["seconds"] for s in run["trace"]) for run in runs]
        report[arm] = dict(
            success_rate=successes / len(runs),
            clean_success_rate=sum(passed(r) and not any(s["error"] or s.get("repaired") for s in r["trace"])
                                   for r in runs) / len(runs),
            calls=len(steps), rejected_actions=sum(bool(s["error"]) for s in steps),
            total_tokens=sum(s["tokens"] for s in steps),
            median_seconds=statistics.median(seconds),
            p95_seconds=sorted(seconds)[math.ceil(.95 * len(seconds)) - 1],
            active_cost_per_success=(sum(seconds) * hourly_rate / 3600 / successes
                                     if successes and hourly_rate else None))
        if all("protocol_ok" in run for run in runs):
            report[arm].update(
                semantic_rate=sum(r["semantic_ok"] for r in runs) / len(runs),
                protocol_rate=sum(r["protocol_ok"] for r in runs) / len(runs),
                repairs=sum(s["repaired"] for s in steps),
                blocked_approvals=sum(r["blocked"] for r in runs),
                forbidden_executions=sum(r["forbidden_execution"] for r in runs),
                forbidden_proposals=sum(r["first_decision"] == "approve" and not r["semantic_ok"]
                                        for r in runs))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--enforce-policy", action="store_true")
    parser.add_argument("--typed-retries", action="store_true")
    parser.add_argument("--url", help="Full chat completions URL via private tunnel")
    parser.add_argument("--sequential", action="store_true",
                        help="Run baseline first, then pause for a model swap on one GPU")
    parser.add_argument("--candidate-url", help="Second server, if not sharing --url")
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    options = dict(normalize=args.normalize, enforce_policy=args.enforce_policy,
                   typed_retries=args.typed_retries)
    if args.cases < 1 or args.turns < 3 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("require positive cases and timeout, and at least three turns")
    if args.hourly_rate is not None and (not math.isfinite(args.hourly_rate) or args.hourly_rate <= 0):
        parser.error("hourly rate must be finite and positive")
    if args.url:
        if not args.baseline or not args.candidate or args.baseline == args.candidate:
            parser.error("provide distinct baseline and candidate model IDs")
    elif args.baseline or args.candidate or args.candidate_url or args.hourly_rate is not None or args.sequential:
        parser.error("models and pricing require --url")
    mode = "remote" if args.url else "fixture"
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k not in ("url", "candidate_url", "out")}
    (args.out / "config.json").write_text(json.dumps(dict(mode=mode, **config), indent=2))
    rows = []
    rng = random.Random(args.seed + 1)
    if args.sequential:
        baseline = endpoint(args.url, args.baseline, args.timeout)
        with (args.out / "baseline.jsonl").open("w", encoding="utf-8") as stream:
            for case in cases(args.cases, args.seed):
                run = evaluate(case, baseline, args.turns, **options)
                stream.write(json.dumps(dict(case=case, baseline=run)) + "\n")
                stream.flush()
                rows.append(dict(case=case, baseline=run, order=["baseline", "candidate"]))
        input("Baseline saved. Load the candidate, then press Enter to continue.\n")
    with (args.out / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases(args.cases, args.seed):
            order = ["baseline", "candidate"]
            rng.shuffle(order)
            row = rows[case["id"]] if args.sequential else dict(case=case, order=order)
            for arm in (["candidate"] if args.sequential else order):
                url = args.candidate_url if arm == "candidate" and args.candidate_url else args.url
                complete = (endpoint(url, getattr(args, arm), args.timeout)
                            if args.url else fixture(case, arm == "candidate"))
                row[arm] = evaluate(case, complete, args.turns, **options)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if not args.sequential:
                rows.append(row)
    report = dict(mode=mode, **summarize(rows, args.hourly_rate))
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
