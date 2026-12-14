"""Replay the frozen Vast pilot without contacting inference servers."""

import argparse
import hashlib
import json
from pathlib import Path

import aci


PILOT = Path(__file__).parent / "runs" / "vast-65801647"
HASHES = {
    "baseline.jsonl": "a82cf09c9932901bf585e710b8cfd1b73288e9395fe4631ee5f9f9ced9b9ad8e",
    "baseline.log": "f260056c130fc35f12c45ba949a10155eae3d840f1a6c132a696013d5964c75f",
    "candidate.jsonl": "c4eecfe7610886379b3f37d711c2291eaaab15f7b7f3fb22308381cf6ed11f9d",
    "candidate.log": "8a2e4ef7e623e7f98f134aec99fd80d6ddb8565d7bd091375965f541a9ab2aa2",
    "config.json": "993ffc1430ec91d2f2fe2bdb943b5d2d62452c2642a4c7dfbf1becf92b490e6b",
    "pairs.jsonl": "d385f702a8b3fa16eeb8c6192ae25dc75c0e36f5dd11d74f955330407c04381c",
    "pilot.md": "a05d5b67b2513e5dcf9c1a27f3fd1d28d735e27d723b61deccdab7011260f25f",
    "summary.json": "b0e246358860192e686232844bc077e3c3716fd720e6ca7cd29e6a956cc7d11f",
}


def replay(case, recorded, turns, normalize, enforce_policy):
    steps = iter(recorded["trace"])

    def complete(messages):
        step = next(steps, None)
        if step is None:
            raise ValueError("Replay would require a new model response")
        reason = "length" if step["error"] == "truncated" else "stop"
        return step["raw"], step["tokens"], reason

    run = aci.evaluate(case, complete, turns, normalize=normalize, enforce_policy=enforce_policy)
    for step, old in zip(run["trace"], recorded["trace"]):
        step["seconds"] = old["seconds"]
        if step["error"] != old["error"] and not step["repaired"]:
            raise ValueError("Replay diverged from the recorded protocol")
    if not normalize and not enforce_policy:
        if run["outcome"] != recorded["outcome"] or next(steps, None) is not None:
            raise ValueError("Strict outcome or call count changed")
    return run


def audit():
    for name, digest in HASHES.items():
        if hashlib.sha256((PILOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pilot integrity failure: {name}")
    config = json.loads((PILOT / "config.json").read_text())
    rows = [json.loads(line) for line in (PILOT / "pairs.jsonl").read_text().splitlines()]
    if [r["case"] for r in rows] != list(aci.cases(config["cases"], config["seed"])):
        raise ValueError("Case generator no longer reproduces the pilot")
    result = {"mode": "offline-replay", "source_sha256": HASHES["pairs.jsonl"]}
    for name, normalize, policy in (("strict", False, False), ("normalized", True, False),
                                    ("guarded", True, True)):
        pairs = []
        for row in rows:
            pair = {"case": row["case"]}
            for arm in ("baseline", "candidate"):
                pair[arm] = replay(row["case"], row[arm], config["turns"], normalize, policy)
            pairs.append(pair)
        report = aci.summarize(pairs, config["hourly_rate"])
        report["estimated_savings"] = (1 - report["candidate"]["active_cost_per_success"]
                                       / report["baseline"]["active_cost_per_success"])
        for arm in ("baseline", "candidate"):
            for key in ("blocked", "forbidden_execution"):
                report[arm][key + "_ids"] = [r["case"]["id"] for r in pairs if r[arm][key]]
        result[name] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(audit(), indent=2, allow_nan=False)
    if args.out:
        if args.out.resolve().is_relative_to(PILOT.resolve()):
            parser.error("Do not write to the frozen pilot")
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)
