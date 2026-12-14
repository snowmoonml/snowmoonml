# Snowmoon engine guide

Run these commands from the engine checkout unless the section says otherwise.

See the [README](../README.md) for the quickstart and [DESIGN.md](../DESIGN.md)
for the architecture and milestones.

[Test workloads](#test-workloads) · [Commands and settings](#command-conventions) ·
[Tensor API](#tensor-api-and-local-packaging) · [Training examples](#training-examples) ·
[CUDA verification](#cuda-verification)

## Test workloads

Run `make test` for the CPU suite and fixed-batch training checks, `make fuzz`
for seeded reference comparisons. `make test-cuda` runs the CUDA suite,
including the bfloat16 arithmetic reference, 64 seeded tensor cases,
Tiny GPT training-step parity, and allocator stability. Set
`FUZZ_START`, `FUZZ_SEEDS`, and `FUZZ_ROUNDS` to replay a reported seed.
Add `FUZZ_DEVICE=cuda` to test on a CUDA device.

Dedicated tests use the library path with a `_test.lua` suffix, such as
`snowmoon/nn/linear.lua` and `tests/nn/linear_test.lua`. Primitive tests
under `tests/ops/` use the public op name. Shared workloads such as Tiny GPT
and fuzzing live directly under `tests/`.

`make test-cuda-allocator` runs 1,000 Tiny GPT training steps with two
alternating shapes. It checks post-collection live bytes, steady reserved
bytes after warmup, and reuse of cached blocks. The workload collects at each
step boundary. Pass `cuda 1000 200 auto` to `tests/gpt_allocator.lua` with
the pinned LuaJIT to also allow automatic collections during steps.
Teardown checks live bytes with native LuaJIT traces still in place.
`make test-cuda-lifetime` checks 50 model replacements in one process.
`make test-cuda-slow` starts with 300 replacements without trimming, then
runs the automatic-GC training check. The replacement workload keeps two
fixed input/target pairs alive in four 256-byte CUDA blocks and checks
that every model returns to that 1 KiB baseline.
`make test-cuda-soak` checks 10,000 training steps with automatic collection
and no forced collection during training. It reports fresh CUDA allocations
by block size, verifies they match per-size live peaks, and limits reserved
memory growth to 1% over the final 2,500 steps. Teardown checks that live
bytes return to baseline and that the remaining cache can be released.
`make test-cuda-trim` compares 50 replacements with and without cache
trimming and measures the first two steps after a trim.
A shared module forward function that reads tensors from `self` avoids
capturing them in the forward closure.

`make milestones` trains and evaluates all four examples and runs the CPU
stability checks. Set `GPT_DEVICE=cuda KWS_DEVICE=cuda ASR_DEVICE=cuda` on
a compatible host to train those models on CUDA.

`make -s performance` reports warmed-up median wall-clock milliseconds for
matmul, softmax, and one Tiny GPT training update. Set `PERF_DEVICE=cuda`
for synchronized CUDA timings. Save the output as a baseline for the same
machine and backend and pass its path with `PERF_BASELINE`. The check fails
if both the first and repeat measurements exceed the baseline by 20%.
Use `--verify-performance IMAGE_ID` with the Modal launcher to record and
replay the CUDA baseline and run the standard CUDA suite on the same card.

## Command conventions

- Use `require("snowmoon")` in Lua scripts and notebooks. The project script
  owns its training and evaluation loop.
- Use Make for checkout tasks such as `make quickstart`, `make test`, and
  `make rock`.
- Run `snowmoon help` to list commands, `snowmoon help run` for an example,
  and `snowmoon --version` for the installed engine version.
- Run a Lua file with `snowmoon run [launcher flags] SCRIPT [script flags]`.
  The launcher selects the pinned LuaJIT and locates the installed modules.
  It forwards arguments after `SCRIPT` unchanged. From the checkout, use
  `bin/snowmoon`. Run `./install` to put the launcher in `$HOME/.local/bin`.
  Use `./install --check` to check prerequisites or `./install PREFIX=/path/to/prefix`
  for a custom install location. `make install` runs the same build checks
  and install steps when GNU Make is already available.
- Run `snowmoon doctor` to check LuaJIT, CPU execution, and CUDA when available.
  `--require-cuda` makes CUDA readiness mandatory. Add `--json` for one
  machine-readable report with `format = 1` and a status for each check.
  Exit codes are `0` for ready, `1` for core failure, `2` when required CUDA
  is unusable, and `64` for invalid arguments. Set `--cuda-lib-dir DIR` before
  the script or on `doctor` to select a CUDA library directory on Linux.
- Install Notebook independently. `snowmoon notebook` delegates to
  `snowmoon-notebook` when that executable is on `PATH`. Extensions own their
  own flags and help.
- Use kebab-case flags for example options. `--help` describes their defaults,
  `--steps` is a total update target, `--checkpoint` specifies the output,
  and `--resume` specifies the input when the example supports resuming.
  Shakespeare and Speech Commands use these conventions.
- Use environment variables for runtime and benchmark controls. Example scripts
  report usage errors to stderr and return exit status 2.

### Replay a Shakespeare training run

The Shakespeare example embeds the resolved recipe in `run.chk` and exports a
readable copy to `run.chk.settings.lua`. Resume reads the embedded settings.
Flags override settings, and settings override defaults. Pass output paths
explicitly. With both `--resume` and `--config`, the config must match the
embedded settings. Use flags for intentional changes such as `--steps`.

```sh
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua --steps 100 --checkpoint run.chk
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua \
  --resume run.chk --steps 200 --checkpoint next.chk
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua --export-settings next.chk
```

The settings file is a single `return { ... }` table with `format = 1`.
It accepts comma-separated named fields or lists, nested tables, quoted strings,
booleans, finite decimal numbers such as `-0.5` and `6e-4`, and `--` line comments.
Fields use identifiers or bracketed quoted keys. Each table uses either named
fields or list entries. The reader rejects duplicate keys, expressions, and
trailing code. The saved recipe records a path relative to the checkpoint or
checkout when available, and uses the full corpus fingerprint to check identity.
Use `--data` to locate an external or relocated corpus.

Snowmoon syncs the temporary checkpoint, publishes it atomically, and syncs its
directory before writing the export. If interrupted between the two writes,
resume still works from the checkpoint. Regenerate the export with
`--export-settings`. Use `--overwrite` to replace an existing training output,
including when intentionally saving back to the resume path. Resume validates
the corpus, recipe, tensor layouts, and optimizer format before applying state.
Saved settings include runtime segments and record effective flag changes at
resume boundaries.

## Tensor API and local packaging

From the repository root, run `make test-ml` with Git, GNU Make, and a C
compiler on a 64-bit macOS or Linux host. This builds the pinned upstream
LuaJIT with GC64, prints its version, and runs the Lua tests. The checkout
and installation live under `build/luajit/`. From the repo root the pinned
interpreter can load the tensor API. Pass flat values in row-major order and
an optional shape. Tensor indices and dimension numbers start at one.

The [quickstart](../examples/quickstart.lua) uses the same public API in scripts
and in a Snowmoon Notebook cell. From the checkout, `make quickstart` runs
it with the pinned LuaJIT. To try the same script on a GPU, run it with that
LuaJIT and pass `cuda`.

With LuaRocks installed, `make rock` builds the local package at
`build/rocks/snowmoon-0.1.0-1.all.rock`. The package contains Snowmoon's Lua
modules and uses the pinned LuaJIT already built by this repository.
`make test-rock` installs it into an empty LuaRocks tree and runs the
quickstart outside the checkout. On a CUDA Linux host with the CUDA
runtime libraries available, use `make test-rock ROCK_DEVICE=cuda`.

`make test-release` records the rock's SHA-256 and runs a clean install,
a real Tiny Shakespeare restart check, the large-vocabulary embedding
check, and performance measurements. Set `RELEASE_DEVICE=cuda` on a CUDA
host and `RELEASE_BASELINE` to the saved timings for that same host. Set
`RELEASE_ROCK` to rehearse an existing archive. The default Tiny Shakespeare
input is checksum-pinned and fetched when missing. Use `RELEASE_CORPUS` to
point at an existing copy.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local xt = x:transpose(1, 2)
xt:set_(42, 3, 2)
print(x:get(2, 3), x:version()) -- 42  1
```

The CPU ops work as functions such as `sm.add(x, y)` and tensor methods
such as `x:add(y)`. Arithmetic also supports Lua operators. Elementwise
ops broadcast shapes from the right and accept Lua numbers as float32
scalars. Comparisons return float32 masks with values `0` and `1`.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local bias = sm.tensor({10, 20, 30})
local totals = (x + bias):sum(2)
print(totals:get(1), totals:get(2)) -- 66  75
```

`sum` and `max` take an optional dimension and a `keepdim` boolean. `matmul`
accepts vectors, matrices, and broadcastable batches. Use explicit extents
with `reshape` on contiguous data. `slice(axis, first, last, step)` uses
one-based inclusive bounds and a positive step. Views share storage.
In-place arithmetic such as `add_` preserves the destination shape and
rejects writes through overlapping expanded views.
`destination:copy_(source)` replaces values between tensors of the same
shape and dtype. It supports different devices and snapshots aliased inputs.

### Gradients

Set `requires_grad = true` when constructing a leaf tensor or call
`x:requires_grad_()` on an existing leaf. `loss:backward()` adds to its
leaf tensors' `.grad` fields. Call `x:zero_grad()` to clear an accumulated
gradient. A result with zero or multiple elements takes a matching tensor seed
as `result:backward(seed)`.

```lua
local sm = require("snowmoon")
local a = sm.tensor({2}, {}, {requires_grad = true})
local b = sm.tensor({3}, {}, {requires_grad = true})
local function loss(x, y) return x * y + x end

loss(a, b):backward()
print(a.grad:get(), b.grad:get()) -- 4  2

local da, db = sm.grad(loss)(a, b)
print(da:get(), db:get()) -- 4  2

sm.no_grad(function()
    a:add_(-0.1 * a.grad)
end)
```

`sm.grad(f)` computes first-order gradients for a single-element tensor
result and returns them in tensor-argument order. Unused inputs return
zeros. It leaves the input tensors' `.grad` fields alone. Use
`sm.no_grad(fn, ...)` for parameter updates or evaluation. Backward checks
the storage versions of values saved during forward, including writes made
through their views. A recorded graph stays available while its result
is live, so repeated backward calls can add to the same leaf gradients.

### Use bfloat16 matrix inputs

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2}, {1, 2})
local weights = sm.tensor({3, 4}, {2, 1}, {requires_grad = true})
local prediction = x:cast("bfloat16"):matmul(weights:cast("bfloat16"))
prediction:sum():backward()
```

Bfloat16 tensors use two bytes per element and preserve their dtype across
views and device transfers. Casts round to nearest with ties to even.
Matmul accepts two bfloat16 inputs and returns float32. The optimizer
updates float32 master parameters, and gradients flow through the casts
in float32. Use `cast("float32")` before other arithmetic.

### Capture a tensor function

```lua
local sm = require("snowmoon")
local loss = sm.jit(function(x, weights)
    return (x:matmul(weights) ^ 2):sum()
end)
local x = sm.tensor({1, 2}, {1, 2})
local weights = sm.tensor({3, 4}, {2, 1}, {requires_grad = true})
loss(x, weights):backward()
```

Use tensor arguments and tensor returns. The callable specializes on the
input metadata and reuses the captured graph on subsequent calls with
matching inputs. Pass each tensor dependency explicitly. Keep Lua constants
fixed, use out-of-place operations, and use tensor operators such as
`sm.where` for decisions driven by tensor values.

Inference replay fuses eligible pointwise chains into one CPU loop or CUDA
kernel. Replay uses the ordinary operators when the tape is recording and a
tensor argument tracks gradients. Use `sm.no_grad(compiled, ...)` to run
inference with tracked arguments.

`sm.nn.softmax(x, axis)` also uses a fused CPU or CUDA kernel for inference,
in both eager and JIT calls. The default axis is the last dimension.
Tracked softmax calls use the original composite and its gradient rules.

## Training examples

### Train an MNIST MLP on the CPU

Run `make mnist` from the repository root. It downloads the four checksum-verified
[MNIST archives from the CVDF mirror](https://github.com/cvdfoundation/mnist),
extracts them into `build/mnist/`, and trains a 784 → 64 → 10 MLP for three
epochs with SGD. The example normalizes pixels to `[0, 1]`, maps digit labels
`0–9` to class indices `1–10`, and reports accuracy on the 10,000-image test
split after training.

```sh
make mnist
make mnist MNIST_EPOCHS=1 MNIST_OPTIMIZER=adamw
```

[The example](../examples/mnist/mlp_mnist.lua) composes `sm.nn.Module`, `Linear`, and
`ReLU`. `model:parameters()` collects the leaf tensors it owns, including
those of its child modules. `sm.nn.cross_entropy(logits, targets)` returns the
mean loss from `[batch, classes]` logits and a vector of one-based class
indices. Both optimizers expose `zero_grad()` and `step()`.

### Train tiny GPT

`make tiny-gpt` trains an 18,017-parameter byte-level decoder on the
[Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
It uses one pre-normalized Transformer block, four causal attention heads,
and a 32-character context. The loader learns its vocabulary from the first
90% of the corpus and takes validation windows from the remaining 10%.
Training reports held-out loss in nats per character and perplexity on the
same seeded validation windows at each checkpoint. It also scores a
Laplace-smoothed bigram trained on the same training split. The default
`GPT_VALIDATION_BATCHES=32` scores 4,096 target positions. Set it to `8` to
replay the original milestone's validation windows.

```sh
make tiny-gpt
make tiny-gpt GPT_DEVICE=cuda
```

Set `GPT_CHECKPOINT=build/gpt.checkpoint` to save model weights, AdamW
moments, and the completed step. Set `GPT_RESUME` to that path and set
`GPT_STEPS` to the new total step count. Use the same corpus and optimizer
settings when resuming.

The example uses `sm.nn.Embedding`, `LayerNorm`, causal `Attention`, `gelu`,
and AdamW. Set `GPT_STEPS` for a shorter check. The Modal launcher accepts
`--plan-gpt`, `--prepare-gpt`, and `--run-gpt`. Its CPU image downloads and
verifies the corpus before the GPU sandbox starts. Set
`SNOWMOON_GPT_VERIFY_STEPS` with `--verify-gpt IMAGE_ID` to run a longer
experiment on the prepared image.

`sm.nn.gelu(x)` uses the tanh approximation. Pass `"none"` as the second
argument for the erf-based form. For contiguous float32 tensors on CUDA,
its eager forward and backward can each use a single kernel.

### Train the Shakespeare-char recipe

The six-layer example uses width 384, six heads, 256-character contexts,
tied token weights, and 20% dropout. It trains in float32 with an effective
batch of 64 and uses microbatches to control activation memory. The
full recipe runs for 5,000 updates and can evaluate 200 batches every 250
updates. The direct command defaults to one CPU update and one validation
batch. It expects the local Tiny Shakespeare corpus.

```sh
make luajit
sh examples/tiny_gpt/fetch_shakespeare.sh build/tiny-shakespeare.txt
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
"$runner" examples/tiny_gpt/shakespeare_char.lua --help
"$runner" examples/tiny_gpt/shakespeare_char.lua --device cuda --steps 32 \
  --microbatch 8 --validation-batches 2 --checkpoint build/shakespeare.chk
```

The pilot uses eight examples per microbatch and two validation batches.
Pass `--resume build/shakespeare.chk` and increase `--steps` to continue to
a new total. Pass `--checkpoint` to save subsequent progress. Use
`--overwrite` if you intentionally save back to the resume path. Keep the
corpus, device, and microbatch size fixed for exact replay. Use
`--checkpoint-every` for the save interval and `--best-checkpoint` with a
separate path to track the best validation loss.

The original positional Shakespeare command continues to serve the benchmark
launchers.

On Ampere or newer, set `SNOWMOON_CHAR_ATTENTION=tiled` and
`SNOWMOON_CHAR_MATMUL=bfloat16` to train this recipe with native tiled
attention. Validation uses the eager FP32 path. Resume with the same
attention setting so the checkpoint recipe matches.

See the [six-layer benchmark](../benchmarks/shakespeare_char/README.md) for the
matched LibTorch run, GPU profiling commands, and acceptance criteria.

### Train a keyword spotter

The Speech Commands v0.02 example trains a temporal Conv1d classifier on
one-second clips. It builds log-mel features on the CPU once and keeps the
archives, WAVs, and features under `build/speech-commands/`.

```sh
make kws-features
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
"$runner" examples/kws/kws.lua --help
"$runner" examples/kws/kws.lua --device cpu --steps 1
"$runner" examples/kws/kws.lua --device cuda --steps 128
```

Training uses class-balanced sampling. Validation reports top-1 and mean
per-class accuracy. Run a fixed training recipe with `--eval-split test` to
score all 4,890 official test clips against the published 88.2% top-1
baseline. [Speech Commands evaluation protocol](https://arxiv.org/html/1804.03209#S7.SS1)

Use `--checkpoint` for the model weights and `--logits-out` for the ordered
evaluation logits. The checkpoint is for inference. `make kws` is the
checkout shortcut and accepts the existing `KWS_DEVICE`, `KWS_STEPS`, and
`KWS_EVAL` overrides.

On CPU, set `SNOWMOON_OPENBLAS` to the path of a shared OpenBLAS library
with 32-bit BLAS integers to accelerate dense matrix products. The Modal
launcher accepts `--plan-kws`, `--prepare-kws`, and `--run-kws`. The
90-second GPU pilot runs the CUDA tests and a short validation run after
CPU feature preparation finishes. Reuse the image ID printed by
`--prepare-kws` or `--run-kws` for the official test benchmark.

```sh
node examples/modal_cuda.cjs --run-kws-benchmark "$IMAGE_ID"
```

The benchmark trains for 3,072 steps on one L4, evaluates the official test
set, and caps the sandbox lifetime at 120 seconds. The verified run reached
88.69% top-1 accuracy (4,337 of 4,890 clips) in 52 seconds of training and
evaluation.

### Train and evaluate speech recognition

The speech example trains a temporal convolution and framewise classifier
with character CTC on Libri-Light's one-hour LibriSpeech subset. It uses
greedy decoding and reports word error rate over the complete official
`test-clean` split. [Libri-Light training data](https://github.com/facebookresearch/libri-light/blob/main/data_preparation/README.md#2-get-the-limited-supervision-train-data) · [LibriSpeech test data](https://www.openslr.org/12/)

```sh
make asr-features
make asr-train
make asr-evaluate
```

Feature preparation uses FFmpeg to decode FLAC and LuaJIT to compute
normalized log-mel features. The archives, feature caches, and checkpoint
live under `build/librispeech/`. Training defaults to 512 updates and writes
`asr-1h.weights`. Set `ASR_STEPS` to change the run length. Set
`SNOWMOON_OPENBLAS` to the path to OpenBLAS for faster CPU matrix products.
`ASR_DEVICE=cuda` selects CUDA for the encoder. CTC alignment and greedy
decoding run on the host by default.

To use the optional C aligner on macOS or Linux, build it with
`make ctc-native` and set `SNOWMOON_CTC_LIB` to the absolute path to
`build/libsnowmoon_ctc.so` when running Snowmoon. LuaJIT loads the library
through FFI. The default installation uses the Lua aligner.
Set `SNOWMOON_CTC_THREADS` to a worker count such as `4` to align independent
utterances concurrently with the native library. The default is one worker.
This also applies to CUDA training, where CTC runs on the host.
For opt-in device alignment, run `SNOWMOON_CTC_CUDA=1 ASR_DEVICE=cuda make asr-train`.
The CUDA path uses NVRTC and keeps logits and logit gradients on the device.
Add `SNOWMOON_CTC_CUDA_SPLIT=1` to compute the forward and reverse trellises in
parallel during training. This uses a second trellis on the GPU.
Add `SNOWMOON_CTC_CUDA_PACKED=1` to try storing only the reachable state range
and its guard entries for each trellis row. Packing is experimental. See the
[LibriSpeech replay results](../benchmarks/asr/README.md#pack-the-reachable-cuda-ctc-states)
for the memory and throughput trade-off.

Set `ASR_RESUME` to a training checkpoint and `ASR_STEPS` to the new total
step count. Older speech weight files still load for evaluation. Set
`ASR_VALIDATION_CACHE` to a speaker-disjoint development feature cache to
report CTC loss and WER before training, every 128 updates, and after the
last update. Reserve the official `test-clean` split for final evaluation.

The 512-update CPU baseline scored 99.94% WER on all 2,620 test utterances.
Evaluation prints five reference and hypothesis pairs and reports WER, CER
including normalized spaces, mean decoded character count, and the blank
share of unpadded frames. `make asr-diagnose` compares a saved checkpoint
with a fresh model on the same speaker-disjoint development cache. Set
`ASR_TRAIN_CACHE`, `ASR_VALIDATION_CACHE`, and `ASR_CHECKPOINT` to the split
and weights used for the run. `make asr-overfit` trains a fixed batch of ten training
utterances and reports CTC loss and WER every 50 steps, up to
`ASR_OVERFIT_STEPS`. It reports the same transcript metrics and stops when
the batch reaches zero word and character errors.

`sm.nn.ctc_loss(logits, targets, lengths, blank)` takes float32 logits
shaped `[batch, time, classes]`, one array of one-based labels per sample,
and optional valid frame counts for padded batches. The blank defaults to
class 1. The loss averages the negative log likelihood across the batch,
dividing each sample's loss by its target length or one for an empty target.
`sm.nn.ctc_decode(logits, lengths, blank)` returns greedy token sequences.
Pass `true` as the fourth argument to also receive a second array with the
number of blank frames for each sample.
`sm.data.word_errors(reference, hypothesis)` returns the edit count and
reference word count so callers can compute corpus-level WER.

## CUDA verification

On a Linux machine with an NVIDIA GPU of compute capability 7.5 or newer, a compatible driver,
and CUDA 12.x runtime libraries, run `make test-cuda`. It runs the same op and
autograd suites on CUDA and checks host transfers, pointwise fusion, and
allocator accounting.
NVRTC selects a target for the active GPU. Bfloat16 matmul uses the CUDA
fallback kernel on Turing and can use cuBLAS on Ampere and newer cards.
`make test-cuda-compile` checks that NVRTC can compile the kernels on a Linux
CPU machine with the CUDA 12.x NVRTC library installed.

For causal attention with head width 64, set `tiled_attention = true` in
the options passed to `sm.nn.Attention`. CUDA BF16 Tensor Cores handle the
tiled training path on Ampere and newer. Use a probability and a seed for
attention dropout. Inference under `sm.no_grad`, JIT capture, and custom
dropout functions use eager attention.

```lua
local sm = require("snowmoon")
local available, reason = sm.cuda.is_available()
assert(available, reason)
local x = sm.tensor({1, 2, 3}, nil, {device = "cuda"})
print((x * 2):to("cpu"):get(3)) -- 6
print(sm.memory.stats().allocated_bytes)
```

`to(device)` copies tensor values and keeps the gradient path across the
transfer. `sm.memory.stats()` reports allocated, cached, and reserved CUDA
bytes, peak allocated and reserved bytes, and allocation-pressure retries.
`requested_bytes` counts bytes in outstanding requests before block-size
rounding, and `peak_requested_bytes` records its high-water mark.
The difference between current allocated and requested bytes is the rounding
overhead. Reserved bytes include cached free blocks.

`sm.memory.empty_cache()` synchronizes CUDA and returns cached blocks to
the driver. Each block backs one allocation, so a live view keeps its
entire backing block allocated. Live bytes, peak values, and the
retry count are preserved. The call is a no-op before CUDA allocation.
Collection is explicit. Complete the model's `sm.memory.scope(...)` before
trimming, or run `collectgarbage("collect")` twice after dropping its Lua
references so weak tensor entries and their backing storage are collected.

### Modal one-shot check

`node examples/modal_cuda.cjs --plan` builds the local test bundle and runs the
CPU tests. It needs no Modal credentials. For the remote steps, use Node 22+
and a configured [Modal SDK profile](https://modal.com/docs/sdk/js/latest#configuration).
Set `MODAL_PROFILE=default` to select a profile named `[default]` explicitly.
`--verify-clean IMAGE_ID` uses the prepared image's toolchain to rebuild
the pinned LuaJIT in a fresh source tree, run the CPU and CUDA suites,
and run the quickstart with only the library on the module path.

```sh
node examples/modal_cuda.cjs --plan
npm install --no-save --prefix build/modal modal@0.12.0
node examples/modal_cuda.cjs --prepare
```

`--prepare` builds the CUDA 12.6.3 image on CPU, builds the pinned LuaJIT,
and runs the CPU tests and NVRTC compile check in that image. When ready to
allocate a GPU, `node examples/modal_cuda.cjs --run` reuses the prepared image
and starts one L4 sandbox. The test command has a 75-second timeout and the
sandbox has a 90-second maximum lifetime. The sandbox exits with the suite,
and the launcher terminates it if the invocation is interrupted.
Pass a prepared image ID to `node examples/modal_cuda.cjs --verify-cuda "$IMAGE_ID"`
to run the current source bundle with that image's existing LuaJIT and CUDA
libraries.
