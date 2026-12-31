# CUDA inference benchmarks

This benchmark runs Snowmoon, PyTorch SDPA, and optionally native
LibTorch SDPA on one CUDA GPU with native BF16 support. Each runtime
uses the same greedy decoding workload.

Run the suite through `snowmoon bench inference`. Hardware and checkpoint settings
live in [config](config/), and [references](references/) contains the
PyTorch and LibTorch adapters. [profiles](profiles/) contains individual
diagnostics. [records](records/) holds selected baselines and their
provenance. Runner output, weights, and binaries go under the ignored
`build/` directory.

Use `--plan` or `--preflight` on a machine without CUDA. The CUDA worker
checks the environment and cache before starting the timing workloads.
Lua expands the resolved plan once for each phase, using the same runtime
matrix for preflight, execution, and grading. The worker logs each timed
cell under its context and runtime name.

```sh
./bin/snowmoon bench inference mistral-24k --plan
make test-inference-plan
```

`--plan` prints the resolved configuration as JSON without probing
CUDA or downloading weights. The runner saves the same document as
`plan.json` in each run directory before setup begins.
This follows Optimum Benchmark's practice of recording the effective
configuration alongside the measurements. The CPU check exercises the
real runner's input validation, following SGLang's CPU-side test
approach. [Optimum Benchmark](https://github.com/huggingface/optimum-benchmark)
· [SGLang CPU tests](https://github.com/sgl-project/sglang/tree/main/test/registered/unit)

Run `make test-cuda-inference` for focused BF16 correctness checks
before timing. It uses synthetic inputs and requires no checkpoint.

The command preflights and automatically grades the selected runtime runs
with a standard policy. Pass `--policy POLICY.json` to set custom bounds.
Add `--preflight` to check the policy and planned measurements without
starting CUDA setup. Completed runs keep the frozen policy, raw trials,
and per-runtime verdict together.
[Benchmark contracts and commands](../README.md#benchmark-contracts-and-adapters)

## Select a workload

```sh
./bin/snowmoon bench list
./bin/snowmoon bench inference mistral-24k --preflight
./bin/snowmoon bench inference smollm3-8k --offline
```

Named cases in the [Lua catalog](config.lua) fix the model and token counts.
They share the same runner, reference adapters, and result format.
Settings such as trial count and prefill chunk size still apply, and
the plan records their resolved values. For exploratory custom workloads,
the [CUDA worker](run.sh) also accepts its environment settings directly.
This adopts PyTorch's shared runner and
single-workload selection pattern in the existing Make workflow.
[PyTorch benchmark runner](https://github.com/pytorch/pytorch/blob/main/benchmarks/operator_benchmark/benchmark_runner.py)
· [PyTorch model benchmarks](https://github.com/pytorch/pytorch/tree/main/benchmarks/dynamo)

For Mistral, compare `mistral-2k`, `mistral-8k`, and `mistral-24k`
to measure the effect of longer prompts with a fixed 1,024-token
output. Compare `mistral-24k` with `mistral-24k-4k` to measure the
effect of longer generation at the same prompt length. All four cases
reuse one checkpoint. For the long generation case, one trial per
runtime is a useful feasibility check before collecting repeated data.

Set `SMOLLM_TRACE_TOKENS=1` to capture a separate, untimed greedy
generation from each runtime. The summary compares every generated
token against PyTorch and records the first mismatch and common prefix.
The raw traces stay in the run directory.

For a cache allocation change, run the Snowmoon adapter directly on a
verified local checkpoint. This isolates the change without running the
other runtimes or rebuilding their references. On the GPU host, set
`LUA_PATH` as shown below and replace `$runner` with the LuaJIT binary.

```sh
export LUA_PATH="$PWD/?.lua;$PWD/?/init.lua;;"
mkdir -p build/kv-cache-check
for preallocate in 0 1; do
    SMOLLM_VARIANT=mistral7b SMOLLM_GENERATED=128 SMOLLM_TRIALS=2 \
    SMOLLM_CHUNK=4096 SMOLLM_DIRECT_BF16_GEMM=1 SMOLLM_COLD_CACHE=1 \
    SMOLLM_KV_PREALLOCATE="$preallocate" SMOLLM_TOKEN_TRACE="build/kv-cache-check/$preallocate.tokens.json" \
        "$runner" benchmarks/inference/long_context.lua \
        build/mistral7b/model.safetensors.index.json bf16-fast 24576 - packed
done
cmp build/kv-cache-check/0.tokens.json build/kv-cache-check/1.tokens.json
```

Cold-cache mode measures empty KV storage on each request after a short
warm-up. Each run reports requested, allocated, and reserved VRAM peaks.

## Set up the GPU

Use a Linux x86-64 container with an NVIDIA driver that supports CUDA
12.8. The default CUDA profile in the [Lua catalog](config.lua) pins the software
environment and accepts GPUs with native BF16 and compute capability
8.0 or higher. Choose a case that fits the available VRAM. Use
`CUDA_VISIBLE_DEVICES` to expose one device. The runner records the
actual GPU and driver along with the workload.

Use `--hardware rtx4090` to reproduce the 48 GB rental checks
from the earlier records. This profile enforces the model, compute
capability, and memory headroom declared by that profile. Those requirements
are included in `plan.json` alongside the resolved checkpoint directory.
The reference adapter's Python dependencies are pinned in
[requirements.txt](references/requirements.txt).

### Vast RTX 4090 template

| Vast template field | Value |
| --- | --- |
| Image Path:Tag | `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel` |
| Launch mode | Interactive shell server, SSH |
| Docker options and on-start script | Empty |
| Disk | At least 30 GB |
| Extra filters | `cpu_arch in ['amd64'] cuda_max_good>=12.8 compute_cap>=890` |

Select one RTX 4090 offer with 48 GB VRAM. Register your own SSH public
key in the provider account and use the endpoint shown for that instance.

## Package and run

From the local Snowmoon checkout, package the current working tree and
the pinned LuaJIT source. The bundle records the engine HEAD and worktree
status and includes the active benchmark and test files.

```sh
bash benchmarks/inference/pack.sh
```

Transfer `build/rtx4090-prep/snowmoon-4090.tar.gz` and its `.sha256`
file over SSH. The archive contains the runtime, benchmark sources,
and smoke checks. Previous run records stay in the checkout. On the
rental, run the following from the directory
containing the uploaded files.

```sh
set -e -o pipefail
sha256sum -c snowmoon-4090.tar.gz.sha256
mkdir -p snowmoon-bench
tar -xzf snowmoon-4090.tar.gz -C snowmoon-bench
cd snowmoon-bench
./bin/snowmoon bench inference smollm3-8k --hardware rtx4090
```

The runner verifies the GPU and driver environment, builds LuaJIT,
runs focused CUDA smoke tests, and downloads the pinned checkpoint.
It checks the two shards against [smollm3.sha256](config/smollm3.sha256).
Repeated runs from this directory reuse the downloaded weights. Use
`--offline` after the first setup to disable downloads and dependency
installation. Use `--checkpoint DIR` to select an existing checkpoint
directory on the instance.

The 8K case uses a 512-token output and three timed requests per runtime
after warmup. Snowmoon uses 512-token prefill chunks and PyTorch uses
one-shot SDPA prefill.

Set `SMOLLM_VARIANT=mistral7b` to run the pinned public Mistral-7B-v0.3
checkpoint at 8K input and 512 generated tokens. It uses approximately
14.5 GB of disk for three weight shards, verified against
[mistral7b.sha256](config/mistral7b.sha256). `SMOLLM_CHUNK` changes the
Snowmoon prefill chunk size. Record changes to that setting with the run.
Set `SMOLLM_DIRECT_BF16_GEMM=1` to benchmark direct BF16 projection
outputs. This requests FP32 compute and allows cuBLAS to select a
kernel for BF16 output. Selection and reduction order can affect
rounding. Include its logit comparison with any timing claim.

## LibTorch comparison

The Mistral runner can compile a native C++ reference against the
LibTorch headers and CUDA libraries that come with the installed
PyTorch image. It reads the same verified Safetensors shards. The
C++ reference uses ATen SDPA in both modes. Its dynamic KV cache
grows by concatenation, and its preallocated cache appends in place.

```sh
SMOLLM_VARIANT=mistral7b SMOLLM_CONTEXTS=24576 SMOLLM_GENERATED=1024 \
    SMOLLM_LIBTORCH=1 SMOLLM_OFFLINE=1 bash benchmarks/inference/run.sh
```

Run this from the same directory after the Mistral checkpoint and
reference dependencies have been cached. Each LibTorch mode runs in
its own process, with checkpoint loading and compilation outside the
timed requests.

Cache lifecycle affects measured time to first token. Snowmoon resets
one cache between requests by default and can reuse its allocated storage.
Use `SMOLLM_COLD_CACHE=1` for fresh Snowmoon cache storage per request.
PyTorch and both LibTorch modes construct a fresh request cache. The
preallocated LibTorch mode allocates its KV tensors during its first
timed forward.

## Collect results

Copy the result directory and its console log back before releasing the
rental. The default output directory is `build/inference-results/<UTC timestamp>/`.
Each context summary includes median end-to-end and first-token latency,
decode throughput, live and reserved memory peaks, and first and last
token IDs. The 512-token full-logit probe reports relative L2 error and
greedy-token agreement. Summaries share a single 512-token probe per
runtime. Set `SMOLLM_PROFILE=1` to also run fixed-depth decode profiles
at 32K for SmolLM3 and 8K for Mistral when that context is requested.
Record GPU details and
the source snapshot with any published result.

## Run history

Keep a short report and aggregate JSON for selected baselines in
[`records/`](records/). Include the workload, runtime and GPU versions,
source and checkpoint revisions, trial counts, timing and memory metrics,
and parity results. Archive complete UTC-stamped runs with their logs,
logit dumps, and profiles, and record the archive location and checksum
in the report.

## Benchmark design

Use the fixed-depth decode profiler to isolate a single decoding step
from the cost of building its KV cache. Run integrated requests
separately so prompt processing, KV writes, and decode are all counted.
This follows the separation between prompt processing, context-depth
generation tests, and integrated tests in
[llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench).

For integrated requests, record time to first token and time per output
token (decode time divided by the number of tokens after the first).
Keep the per-request rows and report their range alongside the median.
Tail latency requires a larger sample and is a serving benchmark,
along with concurrency, queueing, and per-token streaming intervals.
[vLLM benchmark metrics](https://docs.vllm.ai/en/v0.35.0/benchmarking/cli/)

Use profiler runs to explain measured differences. They carry
instrumentation overhead, so take headline timing from unprofiled
runs. Compare the same checkpoint, precision, prompts, and output
length across runtimes and keep a logit probe alongside speed.
Production comparisons also need multiple prompts and a task-quality
check, as in [MLPerf Inference](https://mlcommons.org/2025/04/llm-inference-v5/).

### Forward and request metrics

```sh
export LUA_PATH="$PWD/?.lua;$PWD/?/init.lua;;"
"$LUAJIT" benchmarks/inference/forward_bench.lua "$SMOLLM2_CHECKPOINT" cpu 135m fp32 256 32 256 5 256
"$LUAJIT" benchmarks/inference/summarize_cpu_soak.lua "$CPU_SOAK_JSONL"
```

The forward runner measures prompt-only, decode at zero and fixed KV
depth, and combined prompt plus decode. It counts submitted token
positions and keeps each elapsed sample. Warm-up, cache setup, and
token selection are outside the timing. Use prompt tokens per second
for prompt-only and submitted steps per second for decode. The combined
rate includes both input and decode positions. Record the cache dtype,
chunk size, threads, backend and model revision beside the timings.
[llama-bench boundary and sample format](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

The CPU request summarizer uses local wall time for request and token
throughput. It groups time per output token by request and token gaps
by output interval, with count and percentiles for both. Three optional
latency limits record requests per second satisfying all supplied
limits. Local measurements start inside the model runner. Serving
comparisons start at the client and need an arrival pattern, queue
time, stream boundaries, and request failure counts.
[vLLM client metric definitions](https://docs.vllm.ai/en/v0.36.0/benchmarking/cli/#understanding-the-latency-metrics)

### Matched decode inputs

Set `SMOLLM_FIXED_DECODE=1` when calling `long_context.lua` or the
LibTorch reference directly to feed both runtimes the same synthetic
continuation. At prompt length `L`, decode step `i` reads the zero-based
token `((L + i) * 503) % vocabulary` for `i` starting at one. Both paths
still run argmax. Input tensors are prepared outside request timing, and
the output rows record `decode_input = "fixed-v1"`. Match cache and
precision settings before comparing the timings. The normal CLI grades
greedy inference and keeps these diagnostic rows out of its reports.

Use the same setting with `profiles/profile_decode.lua` to profile the
first fixed decode token at a given cache depth. Set
`SMOLLM_KV_PREALLOCATE=1` to match the preallocated reference configuration.
Use unprofiled trials for request latency and the operator profile for
attribution. Fixed inputs control the amount and content of work. Use a
held-out eval to measure quality.

`profiles/trace_decode.lua` accepts the same fixed-input, chunk, and
cache settings and records the top two logits for each output position.
Use this trace to distinguish a near-tie from a larger logit change
when a candidate changes the selected token.

### Sustained CUDA timing and memory

Use the same inference command for sustained runs. The selected runtime
matrix, minimum measurement duration, and telemetry interval are saved in
`plan.json`. The runner builds the enabled LibTorch references.

```sh
./bin/snowmoon bench inference mistral-24k --offline --duration-seconds 180
./bin/snowmoon bench inference mistral-24k --offline --duration-seconds 180 --gpu-sample-ms 50
```

The runner compares packed Snowmoon, eager PyTorch with a growing
cache, and both growing and preallocated ATen/LibTorch caches. The
two LibTorch runs use the same model loop and SDPA calls. Choose
`mistral-2k-4k` for a 2,048-token prompt and 4,096 output tokens or
`mistral-24k` for a 24,576-token prompt and 1,024 output tokens. Each cell
uses a fresh process and completes at least three requests under the
standard policy. The duration floor counts measured request work. The
sustained defaults for Snowmoon use packed projections, 4,096-token
prefill chunks, and fresh preallocated caches. The plan records any
overrides. Use the short benchmark for exact output traces and the
fixed-depth profiler for kernel attribution.

Each result includes the model-load time and pool peak, first-token
latency, median decode time per token, request range, separate
prefill and decode pool peaks, and pool state at the start and end of
requests. Summaries report the first full-depth request and later
requests separately. The short warm-up can leave shape-specific
compilation or workspace initialization for the first full-depth request.
Use all per-request rows to check whether memory settles after warm-up
or continues rising. Snowmoon's phase pools
also report requested bytes and cumulative collection, free, and
retry counters. Differences in the counters measure activity over
the interval. A growing reserve with a stable live footprint calls
for a pool retention investigation. Growth in both warrants a
lifetime trace. Record failed requests and OOMs alongside successful
runs.

The optional device timeline observes framebuffer memory, clocks,
utilization, temperature, and power. On a multi-GPU host, pass the
physical device UUID with `--gpu GPU-UUID`. The grade reports sampled
device peak and maximum growth above the pre-launch reading. Growth
includes weight loading and warmup. A model-ready memory spike needs a
separate aligned baseline. Treat sampled peaks as lower bounds and keep
the device exclusive. Use the unpolled pass for headline latency and
allocation events to attribute brief spikes to specific operators.
[NVIDIA monitoring reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html) ·
[PyTorch allocator snapshots](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

For serving comparisons, use a representative prompt and output
length distribution and sweep request rate at fixed concurrency
limits. Record TTFT, per-request TPOT, streamed inter-token gaps,
end-to-end latency, requests and output tokens per second, and
goodput under stated latency targets. Include accuracy or task
quality, errors, the sample count, and the length distribution.
MLPerf's 600-second Server/Interactive scenario uses Poisson
arrivals and a benchmark-specific latency constraint. A few
batch-one requests can expose memory behavior and token cost.
The serving percentiles require their own workload and sample size.
[MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) ·
[vLLM benchmark metrics](https://docs.vllm.ai/en/v0.36.0/benchmarking/cli/)
