# Snowmoon ML design

Snowmoon starts as a learning framework for training small models. The transition
to a usable framework comes when keyword spotting trains on one NVIDIA GPU and
matches the published reference under a comparable Speech Commands evaluation
protocol. That result is the v1 acceptance criterion. The first model on the
usable framework is speech-to-text on LibriSpeech, evaluated by word error rate.

The [1.0 roadmap](docs/v1.md) tracks release validation and competitive
performance separately from the implementation milestones below.

## Runtime and hardware

- [The LuaJIT pin](third-party/luajit.commit) specifies one upstream v2.1 commit.
  The CLI and notebook kernel use the same pin. GC64 is required. FFI, `bit`, `jit`,
  and `goto` are available. Source uses LuaJIT's Lua 5.1 baseline. The ML library,
  tests, tooling, examples, and native kernel use zero Python.
- Develop on the local CPU. The original GPU milestones used Ampere or newer
  GPUs. The CUDA 12.x backend targets compute capability 7.5 and up. NVRTC
  uses the device's capability when available and the highest compatible
  target when the installed compiler lacks an exact match. CPU is the default
  device.
- Load CUDA libraries at runtime via FFI. GPU kernels compile at runtime with
  NVRTC. The package build has zero link-time dependence on CUDA. Ship prebuilt
  binary rocks through LuaRocks in the usable stage.

## Layout and dependencies

```text
snowmoon.lua      public entry point: local sm = require("snowmoon")
snowmoon/
  core/           tensor, storage, dtype, device, memory
  backend/        cpu/ for Lua loops and OpenBLAS, cuda/ for cudart, cuBLAS, NVRTC
  ops/            registry, broadcasting, primitives/, composites/
  autograd/       tape, backward, grad, no_grad
  nn/             Module, Linear, Conv1d, LayerNorm, Embedding, Attention
  optim/          SGD, AdamW
  data/           loaders, WAV, mel spectrograms
  jit/            graph capture, specialization, and replay
tests/            Lua tests per op and layer, layer check
examples/         mnist/, tiny_gpt/, kws/, asr/, and the shared Modal launcher
```

Dependencies point down the stack from `nn`, `optim`, or `data` to `autograd`,
`ops`, `backend`, and `core`. These three top-level training layers are peers.
Modules can also use helpers in their own layer. `jit` sits above the eager
layers. External callers use `require("snowmoon")`. Internal dependencies use
literal, dotted `require` calls on one line so `tests/layers.lua` can scan them.

The [notebook repository](https://github.com/snowmoonml/notebook) owns the
browser UI, the local bridge, and the standalone LuaJIT Jupyter kernel.
The kernel loads the ML library through the Lua module path.

## Tensors and memory

Default to `float32`, one-based user indices, and zero-based storage offsets.
A tensor has shape, strides, offset, and a reference to storage. Storage owns the
version counter shared by its views. An in-place op ends in `_` and updates the
storage version on mutation. Backward checks the versions of saved tensors.

Bfloat16 uses packed 16-bit storage. Construction and casts from float32
round to nearest with ties to even. Views and transfers preserve the dtype.
Matmul accepts matching bfloat16 operands and accumulates into float32.
CUDA uses cuBLAS for compatible layouts and a strided NVRTC kernel for
the remaining layouts. Float32 matmul uses one cuBLAS call per group when each
operand has a regular stride across the same batch dimensions. Casts use a
straight-through backward rule.
Gradients and optimizer master parameters stay float32.

Route allocation through `snowmoon/core/memory.lua`. CPU allocations are
released by `ffi.gc`. The CUDA allocator caches size-class blocks after
collection. Requests through 1 MiB round up to powers of two with a 256-byte
minimum. Larger requests use four size classes per doubling to reduce padding.
On a cache miss that would exceed estimated device headroom or the pool
limit, it collects Lua objects, checks the requested size class again,
and releases enough cached blocks to make room if needed. If the driver
still reports out of memory, the allocator can trim the cache and retry
once. CUDA pointwise kernels, contiguous vector
and matrix reductions, rank-three and rank-four reductions, indexed
gradients, fused LayerNorm and softmax rows, successful cuBLAS calls, and fused
CUDA AdamW updates return after submission on the legacy default stream. CUDA
zero fills, casts, and device-to-device copies use the same stream. Pointwise
ops, indexed ops, and view copies up to rank eight pass shapes and strides
through kernel arguments. Pointwise ops of rank two and above use flat indexing
when the broadcast strides describe contiguous inputs and any scalar inputs are constants.
Indexed reads and cross-entropy read a status flag
before returning so invalid labels fail at the call site. The Shakespeare
loader constructs `int32` IDs with `sm.indices`. Integer tensor construction
records the nonnegative value range when it fits Lua's exact integer range.
CUDA can skip the status read while the range fits the operation, the padding
rule permits the values, and the storage version is unchanged.
Cached blocks stay allocated on the device, and work submitted later on the
same stream can reuse them in order. Host reads wait for the transfer to
finish. `memory.stats()` exposes allocator accounting. `memory.snapshot()`
adds size-class and device-wide memory counters. `memory.set_limit(bytes)`
caps the Snowmoon pool, including cached blocks. `memory.scope(fn, ...)`
runs collection when a callback exits and preserves live tensors, shared
views, and graphs through Lua reachability.
`memory.empty_cache()` synchronizes before freeing cached CUDA blocks and
does not run the Lua collector.
CPU kernels start with Lua loops. Set `SNOWMOON_OPENBLAS` to a shared library
with the standard 32-bit BLAS integer ABI to use SGEMM for dense CPU matmul.
CTC also has an opt-in C alignment kernel built with `make ctc-native`.
Lua owns logit validation, allocations, and autograd state. The C kernel
consumes host buffers through the versioned FFI interface and runs the same
log-space recurrence as the Lua aligner.
Optional native CTC workers align distinct utterances in groups. Each job has
its own workspace, and Lua applies the loss reduction in the original batch
order after all jobs in the group complete.

`SNOWMOON_CTC_CUDA=1` selects the opt-in NVRTC aligner for CUDA tensors.
One CUDA block advances each utterance's log-space trellis, with threads
working across its active states. Float64 intermediates keep the same loss
reduction and preserve small gradients. The runtime uploads target metadata
and checks a scalar error status on the host. Logits and gradients stay on CUDA.
The optional split path runs the independent prefix and suffix trellises in
separate blocks and distributes posterior work across frames. It holds both
trellises in scratch and keeps the original reduction order within each class.

## Eager execution and gradients

All ops go through the registry. Out-of-place ops are pure and have no hidden
global state. Each registered shape function is separate from its forward
implementation. One helper implements NumPy-style broadcasting. Generate
in-place variants for operations that support writing back into their input.
The shape function produces an execution plan with the output shape and any
stride or axis metadata the backend needs. Generated in-place ops compute the
result before writing to the destination, so aliased inputs see the original
values. A successful write bumps the destination's storage version once.

Give roughly 20–30 primitives real kernels. They cover elementwise math such as
`add`, `mul`, `div`, `neg`, `exp`, `log`, and `max`, reductions such as `sum` and
`max`, `matmul`, `where`, and the `reshape`, `permute`, `slice`, and `expand`
views. Composites such as softmax, LayerNorm, GELU, and cross-entropy get their
gradients from primitive ops. Fused overrides reuse the same public API.
For contiguous CUDA inputs up to rank four with at most 256 elements on the
last axis, softmax fuses the forward and backward passes. The wider variant
uses register-local values and warp shuffles for pairwise reductions. The backward pass
uses private exponentials and row statistics, and the tape checks the input's
storage version for the max gradient. Other layouts use the composition for
training and a fused kernel for inference.

Wide CUDA LayerNorm saves row means and deviations on single-use tapes
and subtracts the saved means from the original input during backward.
The tape validates the saved input's storage version. Retained tapes use
centered snapshots and can differentiate through those snapshots after
the input changes.

```lua
registry.define{
    name = "mul",
    arity = 2,
    shape = broadcast.shape,
    forward = { cpu = cpu.mul, cuda = cuda.mul },
    save_inputs = gradients.save_other,
    backward = function(g, node)
        local a, b = unpack(node.arguments)
        return node.parents[1] and g * b, node.parents[2] and g * a
    end,
    scalars = true,
    inplace = true,
}
```

The tape owns gradient tracking and only the registry notifies it of new
operations. `loss:backward()` and `grad(f)` invoke the same first-order engine.
Embedding reads only the selected rows, and cross-entropy reads only the
target logit per row. The backward pass accumulates repeated embedding
indices in token order. On CUDA, each row's sorted group fixes the float32
accumulation order while using scratch space proportional to the vocabulary
and number of tokens.
Nested differentiation is deferred beyond v1. Higher-order support needs
gradient recording and a policy for backward rules that use in-place writes
or dedicated kernels, including CTC.
Most backward rules use registered ops. The engine sums broadcast gradients to the
input shape and accumulates every edge when a value is used multiple times.
The traversal drops each intermediate gradient from its accumulation table
after its last consumer so Lua can collect it during the backward pass.
`select` can accumulate into slices of one buffer owned by the current
backward traversal. Existing contributions that may share storage use the
ordinary merge path.
The Shakespeare CUDA example collects at one-third and two-thirds of the
backward traversal so the allocator can reuse released blocks before building
the remaining gradients.
Nodes record versions only for the values read by their backward rule. Saved
versions are checked before leaf gradients are published. `no_grad(fn)` suspends
recording in the current coroutine, including during parameter updates. Ordinary
`backward()` keeps the graph alive while its result is reachable. The CUDA
Shakespeare example builds each microbatch on a private, single-use tape.
Backward removes a node and its traversal reference after its consumers and
gradient rule finish, so collection can release its forward buffers in the
same pass. The tape tracks the same parameter leaves for gradient publication.
Forward tests use hand-worked expected values or known fixtures. Every
differentiable op needs a numerical gradient check before merge.

`jit(f)` captures a pure function with symbolic tensors. The registry runs
its existing shape functions during capture. Replay records ordinary
operators on the caller's tape when an input tracks gradients. A callable caches
up to 16 specializations by input shape, strides, dtype, device, and argument
identity pattern. Pass all tensor dependencies as arguments and keep Lua
constants fixed for the callable's lifetime. Capture rejects in-place
writes, tensor value reads, and changes to autograd state.

Inference replay fuses chains of up to 12 adjacent pointwise operators
with the same output shape. An intermediate can stay in the kernel when its
only consumer is the next operator. Returns, shared intermediates, shape
changes, and non-pointwise operators form boundaries. CPU fusion generates a
Lua loop and CUDA fusion compiles a kernel through NVRTC. Both keep float32
rounding at every original operator boundary and allocate only the final
tensor in each chain.

## Build order

| Phase | Build | Acceptance check |
| --- | --- | --- |
| 0 | Pinned GC64 LuaJIT, package layout, design, layer test | `make test-ml` prints the pinned CLI version and passes the layer test |
| 1 | Tensor, storage, shape, strides, offset, views, versions, memory | A transposed view shares storage and a write through the view bumps its version |
| 2 | Registry, broadcasting, shape functions, CPU primitives, generated in-place variants | Each primitive passes its forward test |
| 3 | Tape, backward, accumulation, `no_grad`, version checks | `c = a*b + a` accumulates the expected gradient for `a` and primitives pass numerical checks |
| 4 (A) | Module, Linear, ReLU, cross-entropy, SGD, then AdamW, and `grad(f)` | MLP trains on MNIST on the CPU |
| 5 (parallel) | Native kernel heartbeat, execution, errors, and tensor HTML | State survives across cells. `x = 2+3` followed by `print(x*10)` displays `50` |
| 6 | CUDA FFI, NVRTC kernels, caching allocator, `memory.stats()` | The same op suite passes on `cuda` |
| 7 (B) | Embedding, LayerNorm, softmax, attention, and GELU composites | Tiny GPT trains on tiny Shakespeare on one GPU |
| 8 (C) | WAV, FFT, mel spectrograms, Conv1d, batching, and scopes | Speech Commands keyword spotting reaches the published accuracy range on one GPU |
| 9 (D) | Opt-in JIT and fusion, fused overrides, bf16, speech-to-text | Speech-to-text reports WER on LibriSpeech |
| 10 | LuaRocks packaging and installation documentation | A binary rock installs and passes a smoke test with the pinned LuaJIT |

Milestone A reached 97.24% accuracy on all 10,000 MNIST test images after
10 CPU epochs with AdamW. Training loss fell from 0.4149 in epoch one to
0.0591 in epoch ten.

Milestone B's 18,017-parameter decoder completed 4,096 updates on both an
A10G and a T4. On each card, held-out loss moved from 4.1837 to 2.1993 nats
per character across the same eight seeded validation batches. Extending
the same recipe on A10G reached 2.1430 at step 6,144 and 2.1349 at step
8,192. A smoothed bigram trained on the same training split scored 2.5179
on those batches. The 1.5 quality target remains open.
A fresh A10G run with 4,096 updates and 32 seeded validation batches scored
2.1598 nats per character over 4,096 sampled targets. The bigram scored
2.4904 on those same targets. Earlier milestone runs used eight batches.
In a paired A10G run, Snowmoon and LibTorch 2.10 trained the same
18,017-parameter decoder for 4,096 AdamW updates from identical float32
weights and the same precomputed batches. Both ended at 2.15983 nats per
character. Validation loss differed by at most 0.00000386 nats over eight
checkpoints, including initialization.
nanoGPT reports 1.4697 on Shakespeare using six layers, width 384, and a
256-character context. Snowmoon uses one layer, width 32, and a 32-character
context. [nanoGPT Shakespeare benchmark](https://github.com/karpathy/nanoGPT#quick-start)

A separate Shakespeare-char example follows the six-layer architecture and
training schedule with seeded dropout, tied token weights, bias-free layers,
gradient clipping, and an effective batch of 64. It uses float32 and accumulates
microbatches in Lua. A 32-update A10G pilot moved held-out loss from 4.30397 to
2.56769 over two fixed evaluation batches. The subsequent 5,000-update run
resumed in a fresh sandbox and reached 1.46584 held-out loss at update 1,750.
Its final held-out loss was 1.68354. Each evaluation used the configured 200
batches. [Six-layer benchmark](benchmarks/shakespeare_char/README.md#5000-update-result)

Milestone C uses the official Speech Commands v0.02 split lists and the
published 12-class test archive. Its initial target is the dataset paper's
88.2% top-1 result on 4,890 clips. [Speech Commands evaluation protocol](https://arxiv.org/html/1804.03209#S7.SS1)

Snowmoon reached 88.69% top-1 (4,337/4,890) after 3,072 training steps on one
NVIDIA L4. The 22,052-parameter model finished training and evaluation in
52 seconds using the prepared feature cache. The benchmark and feature
preparation live under `examples/`. Short WAV, Fourier, and gradient
checks live under `tests/`.

Milestone D uses a character CTC acoustic model trained from scratch on
Libri-Light's one-hour LibriSpeech subset. Its evaluation sums the word edit
counts and reference word counts across all 2,620 `test-clean` utterances.
The data pipeline and model are examples. The engine provides CTC loss,
greedy decoding, and word edit distance. LuaRocks packaging follows the WER
run. [Libri-Light benchmark paper](https://arxiv.org/abs/1912.07875)

The first run trained 74,269 parameters for 512 CPU updates on 286
utterances. Greedy decoding reached 99.94% WER (52,542 edits over 52,576
reference words) on the official split. Every utterance produced at least
one nonblank token, but the initial previews read `T`, `T T`, and `T`.
All evaluation targets passed the label round-trip and minimum CTC frame
checks, including the extra frames required by repeated labels.

A separate CPU run with the same model and optimizer fit two fixed training
utterances sampled with seed 10214. CTC loss fell from 7.7255 to 0.0112 in
200 updates, and the greedy decoder recovered all 35 reference words.
The ten-utterance check with the same seed reached 0.00% training WER
(0 edits over 156 reference words) after 500 updates using CPU OpenBLAS.
CTC loss fell from 9.1446 to 0.0233.

A development baseline held out five of the 24 speakers in the local
one-hour cache with seed 9137. Training used 225 utterances from 19 speakers
and evaluation used 61 utterances from the other five. After 256 CPU
OpenBLAS updates, development CTC loss moved from 8.5421 to 4.1686 and
WER reached 99.95% (1,957 edits over 1,958 words).
On that development split, CER including normalized spaces fell from
99.02% to 86.81%. The checkpoint predicted blank on 22.16% of valid frames
and averaged 25.44 decoded characters per utterance, compared with 169.75
in the references. The five transcript previews contain short repetitions
of a few characters. All 61 utterances produced nonblank tokens.
The ten-utterance rerun with the same diagnostics reached zero character
errors over 827 characters and zero word errors over 156 words at step 500.
It averaged 82.70 decoded characters per utterance, matching the references.

At step 512, development CER was 85.79%, with 28.16 decoded characters per
utterance on average and 27.39% blank frames. A separate check against
LibTorch's float64 CTC used two batches of eight held-out utterances, with
logits from initialization and step 512. The maximum loss difference was
1.06e-7 and the maximum logit-gradient difference was 2.33e-10. This check
compares the CTC objective on shared logits. The end-to-end ASR learning curve
still needs a matched reference run.
