# Snowmoon benchmarks

From the source checkout, use one CLI to discover and run cases.

```sh
./bin/snowmoon bench list
./bin/snowmoon bench train gpt-256 --device cpu --mode check
./bin/snowmoon bench inference mistral-24k --preflight --offline
```

| Workload | Entry point |
| --- | --- |
| Synthetic training comparisons | `snowmoon bench train` |
| Checkpoint inference and cross-runtime CUDA timing | `snowmoon bench inference CASE` · [Inference benchmark suite](inference/README.md) |
| Checkpoint reference and training verification | [SmolLM verification](smollm2/README.md) |

Use the [test suites](../tests/README.md) for correctness checks.

Run `make -s bench` from the engine checkout. The suite uses seeded synthetic
batches and the same model constructors as the training examples. It needs
no dataset downloads.

```sh
make -s bench BENCH_MODE=check
make -s bench BENCH_DEVICE=cuda
make -s bench BENCH_DEVICE=cuda BENCH_MODE=time BENCH_CASE=gpt-256
SNOWMOON_CTC_CUDA=1 make -s bench BENCH_DEVICE=cuda BENCH_CASE=asr
```

| Case | Configuration | Main paths exercised |
| --- | --- | --- |
| `mnist` | 128 images, 784 inputs, 64 hidden units | Dense layers, ReLU, cross-entropy |
| `gpt-64`, `gpt-256` | Batch 2, two layers, width 64, context 64 or 256, 20% seeded dropout | Causal attention, tied embeddings, normalization, GELU |
| `kws` | 32 clips, 98 frames and 24 bands | Strided Conv1d, residual connection, mean and max pooling |
| `asr` | Four utterances of 53 to 96 frames with padding and repeated target tokens | Masking, Conv1d, CTC alignment and backward |
| `dlrm` | 64 examples, 13 dense inputs, four embedding tables | Empty and repeated-ID bags, dot-product feature interactions, binary loss |

The check compares one float32 training update with the CPU path, including
logits, loss, each parameter's gradient, updated weights, and both AdamW
moments. On CPU it repeats the same seeded update. Timing uses a fresh
process per case, three warmup updates, and seven timing samples. Each sample
covers one CPU update or 16 CUDA updates.
It reports median and range in wall-clock milliseconds per update, work per
second, and CUDA allocator peaks. The timed region includes forward,
backward, the optimizer, and device completion. Setup and input generation
run before the timer. Compare the same case, precision, CTC backend, and
hardware for performance regressions. Before interpreting a small difference,
repeat the baseline and candidate in alternating order and check their ranges.

CPU/CUDA parity can detect backend discrepancies. Use the independent
reference tests for code shared between devices. Use real, held-out data
for claims about learning quality.
[Independent GPT reference](../tests/gpt_reference.lua)
· [Shakespeare and LibTorch](shakespeare_char/README.md)
· [Speech Commands](kws/README.md)
· [LibriSpeech](asr/README.md)
· [Recommendation and LibTorch](dlrm/README.md)

## Packed and padded Shakespeare batches

```sh
luajit benchmarks/stage4/packing_scale.lua cpu build/tiny-shakespeare.txt 32 16 37
luajit benchmarks/stage4/packing_scale.lua cpu build/tiny-shakespeare.txt 32 16 73
```

The benchmark uses the same six documents per update in both arms. The
packed arm uses whole-document packing, reset positions, and document
isolation at capacity 128. The padded arm right-pads to the longest document
in each update. Both mask targets outside the documents. Add `--cropped 64`
to include a padding-free cropped-layout arm, or `32` to vary the packed
capacity, and validate matched runs with:

```sh
luajit benchmarks/stage4/packing_scale_report.lua seed-37.log seed-73.log
```

The report requires the complete cropped/padded/packed comparison format,
matched design and distinct seeds, first-update logits/gradient parity,
complete held-out evaluation, counterbalanced execution order, and consistent
realized widths, slots, dense attention cells, and active targets. Compare
active targets per second, input slots, dense attention cells, and held-out
loss together; CPU results cover dense attention on the specific workload.
`benchmarks/stage4/context_extension_summary.lua` reads multiple
`context_extension_report.lua` JSONL rows and checks matched designs, unique
seed/context pairs, complete context cohorts, paired recall wins/losses, and
mean/min/max/sample standard deviation across seeds.

## Matched TinyStories context extension

Run the following with the repository's pinned LuaJIT after the TinyStories
checkpoint is available locally.

```sh
luajit benchmarks/stage4/verify_tinystories.lua build/pretrained/tinystories-1m benchmarks/stage4
luajit benchmarks/stage4/pretrained_retrieval.lua cpu build/pretrained/tinystories-1m
luajit benchmarks/stage4/pretrained_context_extension.lua cpu build/pretrained/tinystories-1m short 37 8 short.chk > short.log
luajit benchmarks/stage4/pretrained_context_extension.lua cpu build/pretrained/tinystories-1m long 37 8 long.chk > long.log
luajit benchmarks/stage4/context_extension_report.lua short.log long.log
```

Both arms start from the pinned weights and use the same supervised examples
and target counts. They process different numbers of input tokens. The
held-out evaluation measures four-choice retrieval and reports an erased-fact
control at each context. Set `SNOWMOON_RETRIEVAL_SUITE=extended` to use the
larger diverse suite (eight training cases and six held-out cases, 24 trials
per context) with its own dataset identity in validation and context-extension
logs. Use multiple seed pairs to check whether the result holds across training
orders. Record timings separately from the retrieval scores.

To verify restart, append a stop update to the training command and write
to a new checkpoint. Then run the same command in a fresh process with a
different output path, the final stop update, and the interrupted checkpoint
as the last argument. Compare the `UPDATE` records and final checkpoints
with the uninterrupted arm.

For a memory comparison at fixed context, use the same arm, seed and update
count and write each run to a separate checkpoint. The benchmark accepts:

- `SNOWMOON_CONTEXT_COLLECTION=auto|scope`. CPU defaults to `scope` and
  CUDA defaults to `auto`. `scope` collects unreachable Lua tensor storage
  after each update and between split microbatches.
- `SNOWMOON_CONTEXT_MICROBATCH=1|2`. Both settings use two examples and two
  active targets per optimizer update.
- `SNOWMOON_CONTEXT_REMAT=off|attention`. The training record includes
  the executed attention recomputation regions.

`MEMORY` rows show live tensor bytes around each completed update. The
training record includes the peak observed since the run began. Record
post-update bytes as well as peak bytes to distinguish memory retained
between updates from the cost of one update. Keep microbatch and
recomputation settings fixed when resuming for exact replay. The collection
policy may change at an update boundary. The comparison report checks the
ordered example IDs and execution policy as well as the training budget.

## Initial verification

The original five cases passed on CPU, on an A10G with CUDA 12.6 and 13.5, and on a
B200 with CUDA 13.5. Both cards passed the CUDA operator suite. The B200
selected `compute_100`, and the offline NVRTC test compiled the same base
and fused kernel sources for `compute_107`. Rubin still needs a hardware run.

The timing samples varied within each setup, so the first timings serve as
smoke measurements. The numerical checks compare the same first update
and provide the compatibility gate for this run.

## Benchmark design

### Suite levels and run policy

Use each level to answer a different question about a change. The run policy
below is the target for organizing the existing commands and records.

| Level | What it answers | Snowmoon entry point | When to run |
| --- | --- | --- | --- |
| Correctness and repeatability | Do outputs, gradients, optimizer updates, and checkpoint resumes agree with the appropriate reference? | [Test suites](../tests/README.md) and `make bench BENCH_MODE=check` | Run small CPU fixtures on each PR. Run device parity for affected backends. |
| Components | Which operator, allocator, or runtime path accounts for a regression? | `make performance` and workload-specific profiles | Use a small fixed baseline for routine checks. Profile affected components during investigation. |
| Representative workloads | Did training-step or inference performance change on stable models and inputs? | `make bench BENCH_MODE=time` and `make bench-inference` | Run a bounded matrix periodically and for performance changes on a matched host. Keep training and inference results distinct. |
| End-to-end workloads | How long does training take to reach a validation target? How much inference traffic can meet a stated latency target? | [TinyStories experiments](stage4/) and [sustained checkpoint inference](inference/README.md) | Run real-data training and longer inference experiments for relevant milestones. Use a serving workload with explicit arrivals and concurrency for serving claims. |
| Release evidence | Which workloads and device profiles can substantiate a claim about this candidate? | `make qualify-candidate` and the dated benchmark records | Run before release. Link each claim to the qualified revision, exact workload, and comparison record. |

One benchmark case is a workload, mode, input fixture and shape, dtype, and
measurement boundary. Keep those stable across revisions. Record the device,
software versions, thread settings, framework revision, correctness result,
and raw repetitions alongside each timing. For a regression decision, use
an accepted baseline measured on the same host and an allowance based on
the observed variation for that metric and case. When a result is close to
the allowance, alternate independent baseline and candidate runs before
making the decision. Keep per-case failures and unsupported configurations
visible alongside any aggregate.

The first shared matrix can use the existing short training fixtures and
a bounded checkpoint prefill and decode case on CPU and a qualified CUDA
host. Let case definitions select the workload and host profiles supply
hardware settings. Longer contexts, memory soaks, multi-device runs, and
quality experiments can use the same result records on a slower cadence.
Use warm step time and throughput for training diagnostics, phase-specific
latency for inference, and measured peaks with the memory accounting source
named. Report time to a fixed validation target for a training efficiency
claim. Report request latency percentiles and completed requests that meet
the latency target per second for a serving claim.

PyTorch tracks representative training and inference suites over time by
device and precision. TensorFlow PerfZero standardizes how workloads run
and how environment details and results are collected. JAX keeps core
benchmarks by subsystem, while MaxText defines separate model-level recipes.
[PyTorch performance dashboard](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_performance_dashboard.html)
· [TensorFlow PerfZero](https://github.com/tensorflow/benchmarks/blob/master/perfzero/README.md)
· [JAX benchmarks](https://github.com/jax-ml/jax/tree/main/benchmarks)
· [MaxText benchmark recipes](https://github.com/AI-Hypercomputer/maxtext/blob/main/benchmarks/Getting_Started_Benchmarking.md)

### Performance numbers and model evaluation

| Question | Headline numbers | Experimental controls |
| --- | --- | --- |
| How fast is training at a fixed workload? | Median optimizer-step time and useful tokens or examples per second. Report cold start, validation, and checkpoint time separately. | Same effective batch, sequence distribution, precision, optimizer, and timed boundaries. Publish the number of padding and loss-bearing tokens and include data loading in a full-loop result. |
| How fast does training reach useful quality? | Wall time and consumed examples or tokens to a preset validation threshold, plus quality at a fixed budget. Plot validation against both wall clock and work consumed. | Match data splits, evaluation cadence, initialization and data-order seeds across runtimes. Report the distribution across independent training seeds and which runs did not reach the target. |
| How fast is local inference? | Model-ready time, time to first token, prefill tokens/s, decode ms/token at fixed KV depths, and warm end-to-end latency. | Same checkpoint and token IDs, dtypes, length buckets and cache budget. Use identical continuation IDs for controlled timing, then measure natural generation separately with a fixed decoding policy. |
| How much traffic can inference handle? | Successful requests/s, output tokens/s, request goodput within all stated latency limits, and p50/p95/p99 TTFT, time per output token, and end-to-end latency. | Measure from the client at prescribed arrival rates and concurrency. Publish prompt and output lengths, errors, timeouts, and counts behind percentiles. Explicitly identify whether token gaps are pooled per interval or summarized per request. |
| What fits in memory? | Device-wide memory peak, settled device use, and the longest context or largest batch that completes within a common memory budget. Publish the accompanying latency. | Observe the same exclusive device with the same sampling cadence and label sampled peaks. Keep allocator live, requested, and reserved peaks, post-request bytes, and GC counts for diagnosis. Use peak process RSS for CPU cases. |
| Did inference quality change? | Mean held-out negative log-likelihood per scored token and perplexity, task accuracy, and exact match on a generation task when applicable. Report deltas from the reference on the same examples. | Pin tokenizer, task revision, prompts, normalization, truncation, BOS/EOS, context window, stride, and scored positions. Publish per-item scores and paired uncertainty across documents or tasks. |

Use two baselines for comparative performance. A matched configuration
with comparable cache policy and precision helps isolate runtime differences.
A separately labeled best supported configuration for each runtime helps
users choose a deployment. Apply the same input, quality, latency, and
memory constraints. Include failures and unsupported cases in the result
table. If aggregating across a fixed set of cases, take the geometric mean
of the direction-normalized ratios and publish the case count and individual
regressions. Retain independent process repetitions as well as samples
within a process. Repeated requests from one process measure within-run
variation. Report request counts with tail percentiles, and collect fresh
process pairs to estimate run-to-run variation.

The [Mistral 7B matched record](inference/records/2026-12-30T171756Z-vast-mistral7b-matched/result.md)
shows why the baseline label matters. At 24,576 prompt tokens, Snowmoon
completed in 9.203 s, PyTorch/Transformers with a growing cache in 10.637 s,
and LibTorch with a preallocated cache in 8.981 s. Snowmoon took 5.8% more
time per decode token and reserved 2.89 GiB more pool memory than the
preallocated LibTorch baseline. That case uses three timed requests per
runtime and one synthetic prompt. At 2,048 prompt tokens, the greedy
traces diverged after one token, which calls for a forced-token timing and
paired quality eval. The [Shakespeare training comparison](shakespeare_char/README.md#current-libtorch-throughput-comparison)
already pairs training rates with held-out loss on the same recipe and is
a starting point for a multi-seed time-to-quality report.

For the first shared LLM quality report, reuse [Snowmoon's evaluation code](../snowmoon/eval/)
for choice likelihood and generation scoring. Start with a pinned small
checkpoint and a PyTorch reference, a held-out text corpus for next-token
loss, and one versioned multiple-choice task such as ARC-Easy. Report raw
and length-normalized accuracy according to the upstream task definition.
Score the same documents, record token counts and per-item outputs, and
use the same task adapter for both runtimes. Expand the same protocol to
Mistral 7B before attaching a quality-preservation claim to its timing
results. For long-context claims, include a held-out task stratified by
context length and evidence position.

[PyTorch compiler dashboard metrics](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_performance_dashboard.html)
· [MLPerf training targets](https://mlcommons.org/benchmarks/training/)
· [vLLM serving arguments](https://docs.vllm.ai/en/latest/cli/bench/serve/)
· [EleutherAI evaluation interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md)
· [Hugging Face perplexity protocol](https://huggingface.co/docs/transformers/en/perplexity)

### Benchmark contracts and adapters

Add a workload by declaring its inputs and measurement policy, then selecting
an adapter that provides the required capabilities. Keep four responsibilities
in the interface so that plugging in another runtime leaves the experiment
definition reusable.

| Part | Owns | Pattern to borrow |
| --- | --- | --- |
| Case | Task and model revisions, input shape or dataset split, dtype and cache settings, seeds, and run budget | lm-eval names tasks and declares data, formatting, and scoring in task configs. MLCube declares task inputs, outputs, and resource requirements. [lm-eval task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) · [MLCube configuration](https://docs.mlcommons.org/mlcube/getting-started/mlcube-configuration/) |
| Runtime adapter | Reports supported operations and returns outputs for the resolved case | lm-eval distinguishes continuation scoring, rolling likelihood, and generation. MLPerf LoadGen defines how the harness submits work and observes completion. [lm-eval model interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) · [LoadGen interface](https://raw.githubusercontent.com/mlcommons/inference/master/loadgen/system_under_test.h) |
| Measurement | Defines timing boundaries, repetitions, metric units, measurement source, and raw samples | Google Benchmark retains run context and repeated observations. ASV records benchmark versions and has distinct time and peak-memory measurement types. [Google Benchmark output](https://github.com/google/benchmark/blob/main/docs/user_guide.md#json) · [ASV benchmark authorship](https://github.com/airspeed-velocity/asv/blob/main/docs/source/writing_benchmarks.rst) |
| Policy | Declares required observations, minimum sample counts, and optional acceptance bounds | k6 applies thresholds to named statistics and reports failures through its CLI. [k6 thresholds](https://grafana.com/docs/k6/latest/using-k6/thresholds/) |

An operator test, a training run, local inference, and online serving need
different sets of required measurements. They can share the report envelope.
A metric declares its unit, scope, aggregation, and sample population.
This lets a policy demand a per-request p95, for example, and reject a
per-token percentile or a sampled device peak passed off as an allocator
high-water mark. Keep the observation method with raw records. For a
sampled memory spike, record the baseline phase, measurement window, and
poll cadence. The spike is the maximum increase over that baseline within
the window. A transient between device polls needs allocator events or
higher-resolution telemetry to quantify. A memory cap or timeout enforced
during the run belongs to the runner. An upper threshold evaluated from a
finished report is an acceptance check.

The first connector replays recorded inference. It reads raw request
trials and emits normalized metrics for each runtime. The demonstration
policy fixes the two token counts and requires timing, decode speed, and
allocator memory. Device-wide peak and spike are optional because this
record contains no device-memory timeline. To require either for a later
experiment, remove `optional` from that metric and supply the corresponding
collector. Numeric `min` and `max` bounds are inclusive. The example
contains no performance target specific to one GPU.

The versioned checker validates the case, declared inputs, and metric types
and reports missing measurements and failed bounds. Optional missing
metrics are listed as unavailable. A well-formed extra metric can stay in
a report for use by another policy. Reproducibility depends on the adapter
retaining raw samples and recording the actual environment and artifact
revisions.

The `eval` command accepts a deterministic `snowmoon.eval.v1`
JSON report. It exposes normalized and raw accuracy, choice log loss,
and mean gold log-probability with the item count. A reusable quality
policy can pin the task, split fingerprint, normalization, and encoded
input identity before applying a minimum accuracy or maximum loss.

```sh
./bin/snowmoon bench eval eval.json --policy arc-easy-policy.json
```

For inference, `--plan` resolves the checkpoint and workload without
downloading or loading it. `--preflight` checks pinned inputs, compatible
measurements, and known sample counts for every selected runtime before
execution. An omitted planned sample count is unknown until collection.

This preflight validates the plan's declarations. The inference runner's
existing host check probes the actual CUDA device, BF16 support, and free
VRAM at execution time. Its short inference mode supplies allocator peaks.
The sustained runner can record a GPU timeline when enabled. Use a
timeline-capable collector to make device spikes mandatory.

#### Reusable runner contracts

Provide typed discovery before execution. A runtime declares workload
kinds and capabilities such as choice likelihood, streaming output, and
compatible devices and precisions. A collector declares the metrics and
sampling modes it can provide. Check the selected combination against the
case and policy. Probe host-specific requirements immediately before the
run. Start with the built-in adapters and an explicit registration for
each external adapter. The CLI can list and describe the same registered
metadata it validates. NVIDIA AIPerf uses typed metadata for endpoints,
separate GPU telemetry collectors, and a CLI for plugin inspection.
[AIPerf plugins](https://docs.nvidia.com/aiperf/plugins/ai-perf-plugin-system)
· [AIPerf collector patterns](https://docs.nvidia.com/aiperf/dev/architecture-internals/ai-perf-code-patterns)

| Declaration | Validation point | Example |
| --- | --- | --- |
| Case inputs | Resolve defaults, validate types, then freeze the resolved plan | Positive integer token counts and trials, explicit dtype, pinned checkpoint and tokenizer, prompt plus output within model context |
| Host requirements | Probe the selected host before setup or allocation | CUDA BF16 support, free VRAM in bytes, local model available for an offline run |
| Execution limits | Enforce during the corresponding phase | Wall time through a supervisor, allocator cap through the engine, separately scoped setup and measurement limits |
| Required observations | Validate producer and collector compatibility at preflight and actual coverage after execution | Request-level decode rate, device peak with a declared sampling method, a memory spike above a model-ready baseline |
| Acceptance thresholds | Apply to the completed measurements | Minimum decode throughput, maximum peak device bytes, maximum increase over baseline, or minimum held-out accuracy |

CWL's typed CLI inputs and outputs, resource requirements, and tool time
limits make the phases explicit. Apply the distinction to profiles such
as `smoke`, `comparison`, and `soak`. A comparison profile can require
independent repeats and physical-device memory measurements. A soak can
require a minimum duration and retained-memory time series. Set numeric
performance targets for the selected workload and host class.
[CWL command-line specification](https://www.commonwl.org/v1.2/CommandLineTool.html)

Use three identities to preserve comparability at scale. The workload
identity captures effective inputs, artifact revisions, and scoring or timing
boundaries. The measurement version identifies the collection and aggregation
method. The execution identity captures runtime version, device, dependencies,
and run settings. A comparison should check the first two and explicitly
declare which execution differences are being measured. Keep run evidence
with the resolved plan, raw trial or item records, summary, and gate outcome.
Use a separate attempt record for timeouts, OOMs, or infrastructure errors.
Retry transient failures as new attempts and retain the original evidence.
ASV versions benchmark definitions, and Inspect saves the plan, status,
results, and sample counts in its logs and uses serializable task inputs to
identify retries. [ASV result format](https://github.com/airspeed-velocity/asv/blob/main/docs/source/dev.rst)
· [Inspect evaluation logs](https://inspect.aisi.org.uk/eval-logs.html)
· [Inspect eval sets](https://inspect.aisi.org.uk/eval-sets.html)

The inference command derives a standard policy from the selected case.
This pins the case's model, revision, and token counts and requires at least
three timed samples. The runner writes the resolved plan and policy into
the run directory. Use `--policy FILE` to apply hardware-specific numeric
limits or different measurement requirements.

```sh
./bin/snowmoon bench inference mistral-24k --preflight --output build/mistral-preflight
./bin/snowmoon bench inference mistral-24k --offline --output build/mistral-scored
./bin/snowmoon bench grade build/mistral-scored
```

Use `--preflight` to stop before CUDA discovery and checkpoint setup.
Each completed policy run keeps `plan.json`, `policy.json`, `preflight.json`,
the raw runtime JSONL and stderr logs, and `grade.json` with per-runtime
measurements and decisions. `run-status.json` records the phase and exit
status even if a runtime fails before grading. The source checkout and
benchmark bundle also record the Git revision and worktree state in
`snapshot.txt`. Exit status `1` from the
grader indicates a policy failure. Status `2` identifies invalid or
incomplete evidence. Add task-specific bounds to the policy for a gated
comparison. The `grade` command works locally from the saved evidence.

#### Comparing runs

```sh
./bin/snowmoon bench compare build/baseline build/candidate
./bin/snowmoon bench compare build/baseline build/candidate \
  --metric request_latency --max-regression-pct 5 --json
```

The comparison reads each run's plan and regrades its raw trials. It
matches runtime and context cells and verifies the measurement version,
checkpoint, timing inputs, and adapter settings. Use `--vary FIELD` for
one deliberate Snowmoon tuning change, such as `snowmoon_prefill_chunk`.
The output carries the observed values and sample counts. A positive
regression percentage means worse performance for that metric.

Use a regression limit for one metric at a time. A gate requires two
distinct run directories, saved policies, and matching captured GPU,
driver, CUDA, and reference-runtime metadata. Recent CUDA runs capture
that metadata in `environment.json`. Older named runs with complete
trials and compatible plans can still be compared descriptively. The
standard policy supplies their missing report contract and the output
labels host evidence as unverified. Read a percentage limit as a policy
decision on the observed data. Establish uncertainty from independent,
interleaved runs before making a general performance claim.

llama.cpp aligns model, workload, and backend settings before comparing
builds. ASV tracks results against named revisions and benchmark versions.
pyperf attaches machine metadata to raw timings, and Benchstat encourages
interleaved repetitions for estimating run-to-run variation. Snowmoon
uses the two run directories as inputs, so comparison needs neither a
manual spreadsheet nor a benchmark service.
[llama.cpp comparison keys](https://github.com/ggml-org/llama.cpp/blob/master/scripts/compare-llama-bench.py)
· [ASV compare](https://asv.readthedocs.io/en/latest/commands.html#asv-compare)
· [pyperf comparison](https://pyperf.readthedocs.io/en/latest/cli.html#pyperf-compare-to)
· [Benchstat](https://pkg.go.dev/golang.org/x/perf/cmd/benchstat)

#### Execution boundaries

| Decision | Snowmoon convention | Reference |
| --- | --- | --- |
| One entry point | Discover, preflight, run, and grade through `snowmoon bench`. Keep training and local inference as distinct workloads with their own timing boundaries. | [TorchBench runner](https://github.com/pytorch/benchmark/blob/main/README.md#using-runpy-for-simple-debugging-or-profiling) · [vLLM benchmark commands](https://docs.vllm.ai/en/latest/cli/bench/) |
| One configuration catalog | Keep case, model, and hardware definitions in a typed Lua catalog. Compose them once and save the exact plan shown by `--plan`. Named cases pin the workload. CLI host and cache settings take precedence over legacy environment defaults. | [Hydra configuration composition](https://hydra.cc/docs/advanced/defaults_list/) · [ASV environment configuration](https://asv.readthedocs.io/en/latest/asv.conf.json.html) |
| One resolved matrix | Expand cases into context and runtime cells in Lua. Preflight, execution, and grading use the same expansion and artifact paths. Adding an adapter changes its registration and invocation in one place. | [Optimum Benchmark scenarios and launchers](https://github.com/huggingface/optimum-benchmark) · [vLLM parameter sweeps](https://docs.vllm.ai/en/latest/cli/bench/sweep/) |
| Isolated workers | Run each cell in its own process. Lua launches typed argument lists and retains each worker's raw trial log. The CUDA bootstrap owns the host probe, dependency and checkpoint setup, and focused smoke tests. A small shell pipeline streams child output to the console and log while preserving the exit status. | [Optimum Benchmark process launcher](https://github.com/huggingface/optimum-benchmark) · [CWL CLI bindings](https://www.commonwl.org/v1.2/CommandLineTool.html) |
| One record per cell | Keep the resolved plan, worker output, and grade as separate machine-readable evidence. Grading can reread the evidence independently of the workers. | [Inspect log files](https://inspect.aisi.org.uk/eval-logs.html) · [AIPerf record processing](https://docs.nvidia.com/aiperf/architecture-internals/architecture-of-ai-perf) |
| Optional collectors | Attach GPU polling to existing cells. Preserve the raw timeline, distinguish device and allocator metrics, and keep the collection interval in the plan. | [AIPerf telemetry architecture](https://docs.nvidia.com/aiperf/architecture-internals/architecture-of-ai-perf) · [NVIDIA SMI monitoring](https://docs.nvidia.com/deploy/nvidia-smi/) |

The CUDA bootstrap consumes the plan's host requirements and checkpoint
selection. It remains the boundary for system tools, dependency checks,
and checkpoint verification. The timed adapters and evidence checker read
the same saved plan. A contributor adding an inference case edits the
[Lua catalog](inference/config.lua). Custom policies are necessary when
the comparison requires workload-specific measurements or thresholds.

Keep correctness and performance tests runnable through the same launcher.
Use separate run budgets for a fast preflight, a repeatable comparison, and
a longer soak. Inference duration and GPU polling are options on the same
command and saved plan. Keep request-rate and concurrency sweeps for a
serving workload with explicit arrival semantics. Short local sessions
can already be replayed and graded from recorded trials.
[k6 scenarios](https://grafana.com/docs/k6/latest/using-k6/scenarios/)
· [vLLM benchmark sweeps](https://docs.vllm.ai/en/latest/cli/bench/sweep/)

| Project | Approach to use in Snowmoon |
| --- | --- |
| [TorchBench](https://github.com/pytorch/benchmark/blob/main/README.md) and [PyTorch compiler benchmarks](https://github.com/pytorch/pytorch/blob/main/benchmarks/dynamo/README.md) | Give each workload a fixed model and reusable batch, and check correctness separately from timing across device and precision settings. |
| [AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency/blob/main/docs/DOCUMENTATION.md) and [MLPerf Training](https://github.com/mlcommons/training/blob/master/README.md) | Use a fixed validation target and report wall-clock time to reach it on real data. Record the model, optimizer, data order, and evaluation schedule. |
| [NVBench](https://github.com/NVIDIA/nvbench/blob/main/README.md) | Benchmark individual kernels across shapes after an end-to-end trace identifies a bottleneck. |
| [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) | Report the settings with each result and keep different workload phases distinct. |

vLLM exposes benchmark commands under one CLI and groups correctness
tests by kernel, model, and feature. FlashInfer uses a dedicated
benchmark entry point for routine timing and keeps correctness suites
under tests. [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/)
· [vLLM tests](https://github.com/vllm-project/vllm/tree/main/tests)
· [FlashInfer benchmarks](https://github.com/flashinfer-ai/flashinfer/tree/main/benchmarks)
· [FlashInfer tests](https://github.com/flashinfer-ai/flashinfer/tree/main/tests)
