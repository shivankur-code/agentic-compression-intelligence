# Agentic Compression Intelligence

**When does a smaller model actually make an agent cheaper to run?**

On an RTX 3090, 4-bit Qwen cut measured worker cost per successful short
workflow by **56.47%** at concurrency one. Running AWQ first on 120 fresh
cases yielded **56.23%** savings, with 118 successes versus 120 for FP16.
On a 4K-token budget ledger at concurrency eight, the same compressed model
cost **9.97% more** per success.

![Savings per successful workflow decline with concurrency and turn negative on ledger retrieval](results/savings.svg)

[Read the experiment](results/README.md) · [Inspect 1,824 executions](results/executions.csv) · [Verify the results](verify.py) · [Review the release criteria](PLAN.md)

### Verify in under a minute

```sh
python verify.py
python -m unittest -q
```

No GPU, model download, API key or Python package installation needed. The
first command checks the synthetic outcomes against the budget rule and
recomputes all 17 comparisons from the published records. One optional
archive test is skipped without the original pilot logs.

### Why measure the whole workflow?

A well-formed tool call can still be wrong. In one run the agent tried five
different spellings of the same SKU. In another it approved a purchase one
cent over budget. The harness records the original recommendation, the policy
veto and the final outcome separately. A veto prevents an invalid execution;
it does **not** earn the model a successful task.

The harness compares identical workloads across precision, serving location,
connection reuse, concurrency, context length and arrival rate. It reports
where savings disappear, not just the fastest configuration. The results
are exploratory measurements on synthetic procurement tasks, not evidence
of production readiness or a reduction in an entire cloud bill.

Independent work using public Qwen checkpoints. No affiliation with QuTwo
or evaluation of its proprietary compression technology.

## Run locally

Python standard library only. Tested on Windows with Python 3.14.
From this directory in PowerShell:

```powershell
python -B -m unittest -v
python -B aci.py --out runs\demo --cases 12 --seed 42 --turns 5
```

Use a new output directory each time. Without a URL, scripted fixtures inject
one bad lookup on every fourth case starting at 0 and a wrong decision on every
fourth starting at 1. Expected: 12/12 baseline, 9/12 candidate, 6/12 clean
candidate successes, 39 candidate calls vs 36 baseline. Fixture timing and
token counts have no inference meaning.

Each pair shares a hidden case, not an action history. Both agents start fresh.
The policy requires lookup, quote, then finish. Only valid calls advance state.
Rejected actions get error feedback and consume a turn. A submitted final
decision after quote is terminal even if wrong. Budgets are one cent below,
equal to or one cent above the quote. No real orders are placed.

- `config.json`: mode, model names, seed, sample size, timeout, turn cap and rate.
- `pairs.jsonl`: one complete pair per line with case, order, outcomes, raw
  responses, errors, token counts and elapsed seconds. Use synthetic data only.
- `summary.json`: written after all pairs complete. Transport, timeout or
  response contract errors abort the run; never analyze partial runs as complete.

## Remote GPU pilot

Use two isolated identical GPU workers on the same host or a private gateway
serving both models. Start with the same Qwen2.5-7B-Instruct revision in FP16
and a verified 4-bit derivative. Match tokenizer, chat template, context length,
server release and generation settings. Record actual weight hashes, quantizer,
calibration data, hardware, drivers, server flags, hourly price and harness hash
in the run log. Do not infer precision from a model alias.

Example on a provisioned Linux host with compatible vLLM already installed,
one command per terminal. Set the two environment variables to verified model
directories first. Adjust the memory settings to the available GPUs.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve "$BASE_MODEL" --served-model-name full --host 127.0.0.1 --port 8000 --max-model-len 4096 --generation-config vllm
CUDA_VISIBLE_DEVICES=1 vllm serve "$QUANT_MODEL" --served-model-name small --host 127.0.0.1 --port 8001 --max-model-len 4096 --generation-config vllm
```

Prefer running the harness on the GPU host to avoid network timing bias.
For local control use a private tunnel, not public inference ports:

```powershell
ssh -N -L 18000:127.0.0.1:8000 -L 18001:127.0.0.1:8001 user@gpu-host
```

In another PowerShell terminal:

```powershell
$models = @('--url','http://127.0.0.1:18000/v1/chat/completions',
            '--candidate-url','http://127.0.0.1:18001/v1/chat/completions',
            '--baseline','full','--candidate','small')
python aci.py @models --cases 6 --seed 99 --out runs\warmup
python aci.py @models --cases 60 --seed 100 --out runs\pilot
```

For a single GPU, omit `--candidate-url` and add `--sequential`. Run the
baseline alone, then at the prompt replace it with the candidate on the same
port. Verify the new model ID and warm it up before pressing Enter. The
baseline checkpoint is `baseline.jsonl`. Fixed order confounds timing; reverse
the order in a separate control before drawing cost conclusions.

For a shared gateway omit `--candidate-url`. The protocol is text JSON
actions, not native tool calling. It requires one choice, string content,
`stop` or `length` finish reason and positive integer `usage.total_tokens`.
Temperature is zero; the seed controls cases and arm ordering, not GPU determinism.
Stop rented workers after the run and check billing.

## Metrics and limits

- Success = exact policy decision and total after both required tools, within
  the turn cap. Clean success additionally requires no rejected action.
- Regression = baseline alone passed. Recovery = candidate alone passed.
  Inspect both lists; an unchanged average can conceal changed behavior.
- Calls and total tokens include failures and retries. Rejected actions exclude
  wrong terminal answers; inspect `outcome` separately.
- Median and nearest-rank p95 use summed client request seconds per task.
  Optional `--hourly-rate` is a **per-worker** rate shared by both arms.
  Active cost per success = all request seconds x rate / 3600 / successes.
  Null means no price or no successes. This proxy includes network time and
  excludes idle capacity, warmup and parallel serving. It is not a cloud bill.

## Audit and recovery

`python -B replay.py` verifies hashes of all eight original pilot files and
replays every recorded response in strict, normalized and guarded modes. It
requires the local `runs\vast-65801647` archive (not included in Git). Use
`--out runs\audit.json` to save to a new file. Replay truncates unused retries
and reuses timings, not new model generations. It cannot measure changed prompts,
typed feedback, server throughput or intervention overhead.

Live switches for `aci.py` (off by default, applied equally to both arms):

- `--typed-retries`: give rejected actions the expected schema and missing
  field names, without revealing the right decision.
- `--normalize`: only after a successful quote, fill absent `action` and/or
  `total_cents` from workflow state for a recognizable final decision. Never
  overwrite model values, accept unknown fields or repair truncated output.
- `--enforce-policy`: block approvals above the original budget using the
  quoted amount. A block is a failed workflow, not a correct model decision.

Semantic rate scores the first recognizable final-stage recommendation,
even if its envelope was incomplete; missing recommendations fail. Protocol
rate requires valid structure without retries or repairs (not a correct
business decision). Success measures the final workflow. Forbidden proposals
count first recommendations; forbidden executions count simulated approvals
after validation. `clean_success_rate` excludes both retries and repairs.

## P1 throughput experiment

Use one vLLM 0.10.2 worker at a time. Pin model and tokenizer revisions, use
`--dtype half --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.89
--generation-config vllm --no-enable-prefix-caching` and omit `--enforce-eager`.
Serve on loopback, forward the port, and run once per model with separate output
paths and the actual allocated hourly rate:

```powershell
python -B sweep.py --url http://127.0.0.1:18473 --model Qwen/Qwen2.5-7B-Instruct --rate 0.22351851851851853 --out runs\p1-fp16
```

After swapping models, repeat with `Qwen/Qwen2.5-7B-Instruct-AWQ` and a new
directory. The sweep uses 60 matched development cases (seed 101), six
warmups per configuration family (seed 102), five turns, and these windows:
strict twice at concurrency 8, typed retries at 8, normalization plus policy
at 1/4/8/16/32, then that same guarded system with JSON guidance at 8.
Guidance requires an action and restricts fields; it does not supply case
values or enforce business policy. Repeat with `--full-schema-only` and a
different output directory to require all fields for each of the three
actions at concurrency 8. This supplementary experiment was added after
weak guidance consistently omitted totals. Repeated cases are not independent
samples.

The window cost proxy uses elapsed wall time x worker rate / 3600 / successes,
including failed calls but excluding startup and warmups. Do not sum concurrent
request durations for cost. Client latencies include network time; server mean
latency is reported only if the vLLM counter delta matches the call count.
No completed summary is produced on a failed sweep. This is a development
screen, not a billing reconciliation or confirmatory benchmark.

## E8-E12: placement, connection reuse, context and load

`matrix.py` is a standard-library client. It does not rent hardware or
transfer files. Use an isolated vLLM 0.10.2 server with `/metrics`, `/tokenize`,
`/v1/models`, and `/v1/chat/completions` available. For remote tests keep
vLLM on loopback and use an SSH tunnel. For colocated tests run the same
three scripts (`matrix.py`, `aci.py`, `sweep.py`) on the serving host against
loopback. Keep line endings identical for source hash checks. Placement and
revision are operator labels: confirm the revision in the actual server logs.
Use the real worker rate, model ID and pinned revision for each run.

Example PowerShell commands (replace placeholders):

```powershell
$common = @('--model','MODEL_ID','--revision','CHECKPOINT_SHA','--rate','0.228611')
python -B matrix.py @common --url http://127.0.0.1:18000 --placement remote --levels 1 8 --transport fresh pooled --repeats 2 --out runs\remote
# On the worker, then return the output directory as runs\local:
python -B matrix.py @common --url http://127.0.0.1:8000 --placement colocated --levels 1 8 --transport fresh pooled --repeats 2 --out local
python -B compare.py runs\remote runs\local --placement-control
```

For E10 run each model with `--levels 1 4 8 16 32 --repeats 3` and separate
output directories. E11 adds `--contexts 256 1024 2048 4096` or longer
targets up to 16384. Increase server context length to at least 1.05 times
the largest target plus 1024 for later turns, and allow enough sequences.
Use `--cases 128` or higher when testing concurrency 64. Start with one
small window; the Cartesian product multiplies inference cost. The default
context 0 uses the original short workflow. Positive targets generate synthetic
SKU budget ledgers with the target row at a seeded position, not filler.
First-turn prompt counts must be within 5% of target on every scored case.
Use the same tokenizer for both models; different case hashes stop comparison.

For E12 add `--arrivals 2` for scheduled arrivals at two workflows/second.
Repeat at other rates in separate directories. The default is a fixed backlog
with bounded active workers; only scheduled windows include client queueing
from intended arrival in end-to-end p95. The original `p95_seconds` remains
summed request time. Inspect `p95_queue_seconds` and individual workflow
times for backlog growth. At equal offered rates below saturation, faster
service alone may not reduce allocated cost. Cost includes the window drain
but excludes warmups, model loading and idle time between windows.

All runs use full action schemas, normalization and the policy veto. Each
worker reuses its own HTTP connection in pooled mode. New connections per
window include the initial connection of every worker; warmups do not warm
client sockets. HTTP failures are not silently retried. Server counter deltas
must match measured calls. Residual = client mean minus server mean, not a
direct network measurement. Optional queue, prefill, decode and token metrics
are included when exported. Keep other clients off this worker.

```powershell
python -B compare.py runs\fp16 runs\awq
```

The comparison checks complete window sets, client source hashes, case
identity, load and placement. Each window is an exploratory point estimate,
not a confidence bound. A placement control cannot pass a model release gate.
Identical seeds across repetitions measure stability, not additional cases.

See [Implementation and test plan](PLAN.md) for the release criteria.
