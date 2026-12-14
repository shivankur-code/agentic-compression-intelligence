"""Recompute the published development screen from synthetic execution records."""

import csv
import math
from pathlib import Path

import aci


ROOT = Path(__file__).parent / "results"


def verify():
    with (ROOT / "executions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        key = row["window"], row["model"]
        groups.setdefault(key, []).append(row)
    if len(rows) != 1824 or len(groups) != 34:
        raise ValueError("Incomplete experiment")
    calls = 0
    print(f'{"Window":<18} {"FP16":>8} {"AWQ":>8} {"Saving":>8} {"p95 FP16/AWQ (s)":>19}')
    for window in sorted({name for name, _ in groups}):
        n = (120 if "reverse" in window else 36 if "ctx" in window or "rate" in window
             else 18 if window.endswith(("fresh", "pool")) else 60)
        cases = list(aci.cases(n, 105 if n == 120 else 103))
        costs, passed, p95 = [], [], []
        for model in ("FP16", "AWQ"):
            runs = groups[window, model]
            times = {float(r["window_seconds"]) for r in runs}
            if len(times) != 1 or not 0 < next(iter(times)) < math.inf:
                raise ValueError(f"Invalid worker time in {window}")
            successes = 0
            for case, row in zip(cases, runs, strict=True):
                if int(row["case"]) != case["id"]:
                    raise ValueError(f"Case order mismatch in {window}")
                if row["executed"] == "approve" and case["total"] > case["budget"]:
                    raise ValueError(f"Forbidden execution in {window}")
                correct = (row["executed"] == aci.decision(case)
                           and row["reported_total"] == str(case["total"]))
                if correct != (row["outcome"] == "success"):
                    raise ValueError(f"Outcome mismatch in {window}")
                successes += correct
                calls += int(row["calls"])
            passed.append(f"{successes}/{n}")
            costs.append(times.pop() / successes)
            p95.append(sorted(float(r["elapsed_seconds"]) for r in runs)[math.ceil(.95 * n) - 1])
        print(f"{window:<18} {passed[0]:>8} {passed[1]:>8} {1 - costs[1] / costs[0]:>8.2%}"
              f" {p95[0]:>10.3f} / {p95[1]:.3f}")
    if calls != 5481:
        raise ValueError("Request count mismatch")
    print(f"{len(rows):,} executions, {calls:,} calls, no forbidden executions")


if __name__ == "__main__":
    verify()
