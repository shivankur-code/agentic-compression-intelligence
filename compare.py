"""Matched development screens, not statistical deployment approval."""

import argparse
import json
from pathlib import Path


def read_run(directory):
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    expected = {f"ctx{size}-c{level}-{mode}-r{rep}"
                for size in config["contexts"] for level in config["levels"]
                for mode in config["transport"] for rep in range(1, config["repeats"] + 1)}
    if not summary or set(summary) != expected:
        raise ValueError(f"Incomplete matrix: {directory}")
    return config, summary


def compare(baseline, candidate, placement_control=False):
    a, reference = read_run(baseline)
    b, trial = read_run(candidate)
    matched = ["seed", "cases", "arrivals", "code_sha256", "max_model_len"]
    if placement_control:
        matched += ["model", "revision", "rate"]
        if a["placement"] == b["placement"]:
            raise ValueError("Placement control requires different client locations")
    else:
        matched += ["placement"]
    for field in matched:
        if a[field] != b[field]:
            raise ValueError(f"Unmatched {field}")
    if reference.keys() != trial.keys():
        raise ValueError("Unmatched experiment windows")
    report = {}
    for key, base in reference.items():
        test = trial[key]
        if (base["cases_sha256"] != test["cases_sha256"]
                or base["cases"] != test["cases"] or base["cases"] != a["cases"]):
            raise ValueError(f"Unmatched cases: {key}")
        cost_a, cost_b = base["allocated_cost_per_success"], test["allocated_cost_per_success"]
        savings = 1 - cost_b / cost_a if cost_a and cost_b else None
        gap = (test["successes"] - base["successes"]) / base["cases"]
        latency = test["p95_end_to_end_seconds"] / base["p95_end_to_end_seconds"]
        report[key] = dict(savings=savings, reliability_delta=gap, p95_ratio=latency,
                           blocked=test["blocked"], forbidden=test["forbidden"],
                           residual_change_seconds=test["client_residual_seconds"]
                           - base["client_residual_seconds"],
                           meets_point_targets=(not placement_control and savings is not None
                                                and savings >= .40 and gap > -.02
                                                and latency <= 1.10 and test["forbidden"] == 0))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--placement-control", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.placement_control),
                     indent=2, allow_nan=False))
