# When does 4-bit inference pay for an agent?

The primary comparison is **allocated worker time per successful workflow**.
A faster invalid answer is a cost, not a saving. The [execution data](executions.csv)
includes failures, retries and vetoes. Run `python verify.py` from the project
root to regenerate all 17 matched comparisons, including the less favorable ones.

## What changed the result

**Placement.** On the same 18 short cases at concurrency eight, moving the
pooled client from an SSH tunnel to the GPU host reduced the AWQ window from
6.48 to 3.40 seconds. FP16 also improved, from 8.52 to 5.59 seconds. The
relative saving rose from 23.95% to 39.16%. Fresh connections on the host
took 3.40 seconds for AWQ: connection reuse mattered mostly over the tunnel.

**Concurrency.** Short inputs, colocated client, persistent HTTP. The first
pass used 60 cases. After inspecting those results we selected three levels
to rerun on 120 fresh cases with model order reversed.

| Active workflows | FP16 first: savings | AWQ first: savings | AWQ first: successes (AWQ vs FP16) |
|---:|---:|---:|---:|
| 1 | 56.47% | 56.23% | 118 vs 120 |
| 4 | 44.44% | 43.52% | 117 vs 120 |
| 8 | 36.70% | 34.42% | 118 vs 120 |
| 16 | 22.84% | Not repeated | - |
| 32 | 7.40% | Not repeated | - |

At concurrency four the repeat missed the two-percentage-point reliability
margin. At one, both point estimates met the cost, reliability and latency
targets, but neither establishes statistical noninferiority.

**Longer inputs.** Rather than padding prompts, we embedded each budget in a
synthetic SKU ledger. At 4K tokens and concurrency eight, FP16 succeeded on
26/36 and AWQ on 24/36. AWQ proposed approval on all 12 over-budget cases.
The application vetoed all 12. The cost per success **increased 9.97%**.
This test changes both context length and retrieval difficulty. It does not
isolate a memory bottleneck or establish which reasoning step failed.

**Scheduled load.** At six arrivals/s, client queue p95 fell from 3.07 s
to 0.14 s; savings were 32.93%. At two arrivals/s AWQ cost 1.57% more per
success. Each window had only 36 arrivals, not a steady-state capacity test.

## Two failures worth inspecting

In the reversed single-workflow run, case 44 requested `A786966`. AWQ
returned `A7869666`, `A78696`, `A7869`, `A786`, then `A787`. All five
lookups were structurally valid; none matched the request. In case 57
the model approved 74,700 cents against a 74,699-cent budget. The policy
check prevented execution. Neither intervention counts as a success.

The next experiment should bind validated identifiers to tool arguments and
retrieve budgets by exact key before inference. Keep raw recommendations
separate from executed decisions to distinguish orchestration gains from
compression gains.

## Measurement record

- One RTX 3090, vLLM 0.10.2, FP16 compute, CUDA graphs, max sequence length
  6,144, max 32 sequences, memory fraction 0.89, prefix caching off.
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)
  versus [official AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ/tree/b25037543e9394b818fdfca67ab2a00ecc7dd641)
  with AWQ Marlin. Temperature zero, 128 generated tokens per turn, five
  turns, full action schemas. No structural repairs were used.
- Short cases use seed 103, reversed cases seed 105. Smaller windows reuse
  prefixes of the first set. Ledger windows used 36 cases with seed 103 and
  measured first prompts of 1,009-1,028 or 4,078-4,107 tokens. These are
  **1,824 executions, not 1,824 independent examples**.
- Matched hourly rates cancel: savings = `1 - (AWQ seconds / AWQ successes)
  / (FP16 seconds / FP16 successes)`. `window_seconds` repeats for each row
  in a window; count it once. `elapsed_seconds` includes queue delay for
  scheduled arrivals. p95 uses nearest rank. Warmups, model loading, offline
  scoring and idle time outside each window are excluded. Not a cloud bill.
- The measured run used a temporary synthetic HTTP driver with local scoring.
  The repository's [matrix runner](../matrix.py) supports comparable new
  experiments, not a bit-for-bit reconstruction. The CSV is a reduced export
  of measured records, not raw prompts, infrastructure logs or model weights.
  The verifier checks final decisions and totals against generated cases,
  not the contents of every intermediate action.
