# Implementation and test plan

## Decision

Choose the cheapest configuration that preserves workflow reliability.
The current MVP measures one task template. It cannot justify a deployment
decision, economic claim or general conclusion about compression.

## Milestones and exit tests

### 1. Paired replay and oracle (implemented)

- Run `python -B -m unittest -v` and the 12-pair demo in the README.
- Check below/equal/above budget, duplicate JSON keys, invalid action shapes,
  premature finish, unknown action, wrong numeric type, exhausted turn budget,
  recovered errors, wrong decisions, cost of failed attempts and zero successes.
- HTTP integration: two local servers must each receive nine requests for
  three cases, with 108 reported tokens per arm. Missing usage must produce a
  nonzero exit and no summary. Reusing an output directory must fail.
- Re-run after every change. Compare outcomes and traces excluding timings.

### 2. Hardware pilot (development runs complete; confirmation pending)

P0 verified the frozen seed-100 pilot with `python -B replay.py`. P1 tested
60 new seed-101 cases across ten windows per model, including a same-model
repeat and supplemental full-schema decoding. Neither the initial nor the optimized experiment
cleared the 40% cost target. The repeated windows are not independent evidence.
Next: run the full schema with the client colocated, alternate model order,
compare paid worker windows at matched arrival rates and test lower-cost
hardware. Keep the policy veto and separately report every model violation.

1. Verify model provenance and record the environment described in the README.
   Set a spend cap before provisioning. Run six unscored warmups per arm.
2. Run 60 cases, seed 100, cap 5. Expect 20 cases per budget stratum and
   360-600 total requests. Inspect every disagreement and ten matched pairs.
3. Require 60 complete pairs, valid usage and no infrastructure errors.
   If baseline success is below 90%, investigate protocol or task fit before
   scaling. Freeze any revisions and rerun with fresh development cases.
4. Swap GPU assignments and repeat. Run full vs identical full under separate
   aliases to estimate nondeterminism. Investigate a success gap above 2 points
   or median latency difference above 10% in that control before proceeding.
5. Add automated tests for timeout, HTTP 500, truncated replies, non-string
   content, wrong totals and extra fields. Verify failed runs cannot be promoted.

### 2a. E8-E12 development screen complete; confirmation pending

The [GPU results](results/README.md) show repeatable point savings
above 40% for one active short workflow, not for all workloads. At four
active workflows the reversed-order run missed the reliability margin.
Before confirmation test deterministic SKU binding and budget retrieval
against raw ledger input, retaining unassisted recommendations and veto counts.

Follow the [matrix runbook](README.md#e8-e12-placement-connection-reuse-context-and-load).
First compare remote vs colocated with the same pinned model and serving
settings. Compare fresh vs pooled connections within each placement. Then
freeze the client configuration and compare FP16 vs AWQ under full schemas.
Use identical contexts and arrival rates, and alternate model order between
independent runs. Reject contaminated windows, drifting token counts or
nonmatching case hashes. Record failed and unsupported configurations too.
Longer ledgers test budget retrieval, not long-horizon autonomy. Do not
extrapolate from the local HTTP stub to real model performance or GPU cost.

### 3. Expand workload coverage (3-5 days)

- Separate scenario generation, state transition and independent oracle.
  Add partial deliveries with split quotes, invoice reconciliation with
  duplicate line items, and multi-turn supplier substitutions. Add independently
  authored reference answers, including impossible requests requiring review.
- Include short (3), medium (6-10) and long (15-25) required action paths.
  Cap each at required steps + 2. Vary language, irrelevant fields and tool
  order only in labeled slices. Test every terminal state and transition.
- Add forbidden approval count, per-stage first divergence, recovery turns,
  prompt/completion tokens, model fingerprint and peak GPU memory. Preserve
  raw runs. Hard-fail if either arm silently serves an unintended checkpoint.
- Enforce disjoint development and evaluation templates and case IDs. Check
  that hidden totals and supplier IDs never appear before their tool response.
  Have a second reviewer check 30 oracle labels per family. Resolve every mismatch.

### 4. Confirmatory benchmark and statistics (2-4 days plus compute)

- Pre-register one candidate, one baseline, task mix, rate assumptions and
  thresholds before opening the holdout. Screen other precisions on development
  cases only. Do not pool incompatible serving stacks as precision-only effects.
- Plan at least 1,200 paired cases, balanced across four workflow families.
  Estimate discordance q on development data. For 80% power at zero true
  difference, one-sided 5% alpha and 2-point margin, start with
  `ceil((1.645 + 0.842)^2 * q / 0.02^2)` independent pairs; at q=0.10
  this is 1,547. Increase for clustering using pilot simulation. Freeze N
  before collection. Repeated seeds on the same task are not independent.
- Implement paired stratified bootstrap (10,000 resamples, seed 7301) by
  independent scenario, retaining both arms and all repeats together.
  Validate on identical arms, known regressions, swapped arms and zero-success
  samples. Flag sparse/degenerate samples as inconclusive; use an exact paired
  noninferiority method for sparse discordance before claiming a pass.
- Measure actual spend separately: isolated equal-duration serving windows,
  same offered workload and concurrency, alternating arms, include idle time
  and retries. Log allocated worker-seconds and successes for each independent
  window. Bootstrap matched windows for economic bounds, not individual calls.
- **Pass only if** lower one-sided 95% bound for candidate minus baseline
  success is above -0.02, upper one-sided 95% cost-per-success ratio is at
  most 0.60, p95 latency is at most 1.10x baseline, and no forbidden approvals
  are observed. Report event counts and uncertainty; zero observed is not
  proof of zero risk. Missing data or insufficient precision = inconclusive.

### 5. Adaptive recovery experiment (3-5 days)

Compare full-only, compressed-only and compressed with escalation after a
rejected action. Route only on information visible at runtime, never the oracle.
Test replay idempotency and ensure escalation cannot duplicate a submitted
action. Charge both attempts. Freeze the policy on development data, then run
a new holdout under the same gates. Publish paired traces, trade-offs, failures
and a reproduce command even if compression loses.
