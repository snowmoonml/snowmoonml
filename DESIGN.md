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
Gradients for bfloat16 tensors use float32 storage.

Select double precision with `sm.tensor(values, shape, { dtype = "float64" })`.
Elementwise math, views, padding, concatenation, reductions, softmax, and matmul
support double precision on CPU and CUDA. Lua scalars use the tensor's arithmetic
precision. Use an explicit cast to mix float32 and float64 in ordinary arithmetic.
Float64 matmul uses OpenBLAS or cuBLAS when available for the layout and a strided
fallback otherwise. Neither BF16 precision scope narrows double-precision tensors.

Float64 leaves and optimizer state use double precision. Reverse-mode seeds and
forward-mode tangents for double-precision outputs use float64. Casts return
gradients in the source tensor's gradient dtype. Gradcheck uses tighter defaults
when both the differentiated inputs and the output use float64. Safetensors and
DLPack preserve the dtype. JIT replays double-precision pointwise ops through the
registry. Operators with narrower kernels, including gather and convolution,
report unsupported float64 inputs.

### Mixed precision

Use `sm.autocast({ activations = "bfloat16" }, forward, ...)` to store
eligible CUDA Linear, SiLU, exact GELU, and causal softmax outputs in BF16.
Linear with bias writes the rounded result after adding the bias in FP32.
Contiguous SiLU and exact GELU can read a BF16 input and write a BF16 output
without a temporary FP32 activation. Shape-only operations preserve storage
dtype. Reductions that need FP32 widen BF16 inputs, and an explicitly requested
reduction dtype still takes precedence. CPU execution uses its ordinary dtypes.

Parameters, their gradients, and optimizer state stay FP32 for BF16 training.
Use `sm.matmul_precision("bfloat16", fn, ...)` separately to request BF16
matrix arithmetic with FP32 accumulation. The string form `sm.autocast("bfloat16", fn, ...)`
selects the narrower set of activation kernels used by the Shakespeare
example. Nest `sm.autocast("float32", fn, ...)` and explicitly widen any BF16
inputs to run a sensitive block in FP32. Autocast is eager-only. Recomputation
restores the forward policy, and backward rules keep FP32 gradients.

### FP16 training

Use `sm.autocast("float16", forward, ...)` for eager CUDA training.
Matrix multiplies use binary16 operands and FP32 accumulation. Backward
matrix multiplies round the scaled cotangent to FP16 at the operand boundary.
Eligible Linear outputs can use FP16 storage. Losses, parameter gradients,
and optimizer state use FP32. Outside CUDA autocast, explicit float16 tensors
support casts, views, copying, and matmul on CPU and CUDA. Safetensors and
DLPack preserve binary16 storage on round trip.

```lua
local scaler = sm.optim.GradScaler()
optimizer:zero_grad()
local logits = sm.autocast("float16", forward, inputs)
local loss = sm.nn.cross_entropy(logits, targets)
scaler:scale(loss):backward()
local applied = scaler:step(optimizer)
```

Call `scale(loss):backward()` for each microbatch at the same scale, then call
`step` once. Normalize the microbatch losses for the effective batch as usual.
`step` unscales copies of the gradients, checks them for NaN and infinity,
and optionally clips using `{ max_grad_norm = limit }`. It returns false and
reduces the scale on overflow. The original gradients stay scaled until the
caller clears them. Advance any update-based schedule only when `step` returns
true. Custom loops can use `unscale(gradients)` and `update(applied)` directly.
`unscale` returns nil when any gradient is nonfinite.
Save the scaler alongside the optimizer as a checkpoint component.

### Quantized Linear inference

`sm.nn.quantize_linear(weight, { bits = 8, bias = bias })` converts one dense
projection and returns a module with packed weight, scale, and optional bias
buffers. INT8 defaults to one symmetric scale per output row. INT4 defaults to
one scale per 64 consecutive input features in each row. Set `group_size` to
use smaller groups. A partial last group is supported.

Each row starts on its own 32-bit word. The first weight occupies the least
significant bits. Signed two's-complement codes are multiplied by FP32 scales
with zero offset. The CPU and CUDA kernels read these words directly and return
FP32. A quantized layer can be used in a compiled inference module.

To load packed weights, build `sm.nn.QuantizedLinear(in_features, out_features,
{ bits = ..., group_size = ..., bias = true })` with the matching layout, then
load the module checkpoint. Set `bias = true` for checkpoints that include a
bias. Both native checkpoints and Safetensors preserve the packed buffers.
Loading verifies the format and scales before copying state. The layout is
Snowmoon's weight-only format. Keep sensitive projections in FP32 or choose
INT8 or INT4 per layer by comparing real inference outputs.

### Allocation and execution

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
CUDA AdamW updates return after submission on the current stream. CUDA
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
Cached blocks stay allocated on the device. Default-stream work can reuse
them in submission order. While side streams are open, the allocator batches
retired blocks behind CUDA events and returns those blocks to the pool after
the events complete. `memory.stats().pending_bytes` counts the portion of
cached memory awaiting those fences. Host reads wait for the transfer to
finish. `memory.snapshot()`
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

### Native CUDA Graph replay

```lua
local graph = sm.cuda.graph(forward, { example_input })
local first = graph:replay(first_batch)
local second = graph:replay(second_batch)
graph:close()
```

The example tensors define input shapes and dtypes. Capture traces the
function once, prepares graph-owned buffers and metadata, and records only
the CUDA kernel submissions on a private stream. Replay stages fresh values
into the same input addresses and launches the executable graph on the stream
that requested capture. Views, casts, pointwise kernels, reductions, softmax,
and packed Linear projections are supported. The capture validates operators
before building the executable and currently covers inference regions.

`replay` returns independent output tensors. `replay_into({ output }, input)`
copies results into caller-owned outputs and reuses GPU tensor buffers for
contiguous inputs and outputs. Captured tensor constants keep their storage
addresses and observe in-place updates. Capture a new graph after replacing
one of those tensors or changing an input shape or dtype. Explicit close waits
for outstanding work before releasing the executable and its buffers.

### CUDA streams and events

```lua
local main = sm.cuda.default_stream()
local worker = sm.cuda.Stream()
worker:wait_stream(main)
local output = worker:scope(function()
    return input:matmul(weight)
end)
main:wait_stream(worker)
```

CUDA operations begin on the default stream. A scope changes the stream for
its coroutine and restores the prior stream when it exits. Side streams are
non-blocking. Use `wait_stream` or `wait_event` to order a producer and a
consumer across streams. The example assumes the input and weight were
produced on the default stream. Buffer retirement is automatic, including
buffers that go out of scope before their kernels finish.

Record `sm.cuda.Event()` on the current stream with `event:record()`, or pass
the stream explicitly. Events and streams support `query` and `synchronize`.
Use `sm.cuda.Event({ timing = true })` for `start:elapsed_time(finish)` in
milliseconds. `sm.cuda.synchronize()` waits for the device. Side-stream host
transfers wait for that stream to finish the transfer. Closing a stream
drains its work and releases its cuBLAS handles.

### CUDA data parallel training

Run one LuaJIT worker per GPU with a distinct `CUDA_VISIBLE_DEVICES` set
before CUDA initializes. Install NCCL 2.19 or newer on the workers. Snowmoon
loads `libnccl.so.2` when a worker uses distributed training. Set
`SNOWMOON_NCCL_LIB_DIR` when the library is outside the loader search path.

Rank zero calls `sm.distributed.unique_id()` and shares the resulting hex
string with the other workers through the job launcher or a private rendezvous
file. Keep the rank-zero process alive during rendezvous. Each worker supplies
its zero-based rank and the total number of workers.

```lua
local group = sm.distributed.init({ id = id, rank = rank, size = world_size })
local replica = group:replicate(model)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.001 })

for input, target in local_batches do
    optimizer:zero_grad()
    local loss = sm.nn.mse_loss(model(input), target)
    loss:backward()
    replica:sync_gradients()
    optimizer:step()
end

group:close()
```

Place the model on CUDA before calling `replicate`. It checks the named
parameter and persistent buffer schemas, then broadcasts their initial
values from rank zero. Start each optimizer with the same settings and state.
For a resumed run, load the same optimizer checkpoint on every rank. Save
shared checkpoints from rank zero. Manage buffers that update during forward
and each rank's data and RNG state in the training script.

Use disjoint, equally weighted local batches and the same collective call order
on all ranks. For gradient accumulation, call `sync_gradients` once per
optimizer update, after all local backward calls. It averages FP32 or FP64
gradients in buckets on the current CUDA stream and replaces each parameter's
`grad`. A missing gradient contributes zero. Parameters missing a gradient
on every rank keep `nil`, so the optimizer skips their update. Synchronize
before clipping gradients. Each worker keeps a full model and optimizer.

The job launcher should terminate the other workers if a rank exits or stalls
during a collective. Call `group:close()` on successful completion on all
ranks and `group:abort()` on errors. Run the independent two-worker test with
`make test-cuda-distributed`.

### CUDA sharded training

Use `group:shard(model)` to partition a CUDA module's parameters over the
same NCCL process group. Pass the returned rank-local parameters to the
optimizer. Models access their weights through named module members.
Sharding takes ownership of those members, so release any separate references
to the original full tensors.

```lua
local sharded = group:shard(model)
local optimizer = sm.optim.AdamW(sharded:parameters(), { lr = 0.001 })

local function loss_fn(module, input, target)
    return sm.nn.mse_loss(module(input), target)
end

for input, target in local_batches do
    optimizer:zero_grad()
    local loss = sharded:backward(loss_fn, input, target)
    optimizer:step()
end
```

Each rank owns a contiguous slice of every FP32 or FP64 parameter. Snowmoon
gathers weights for the whole forward and backward call and reduce-scatters
the mean gradients. Only the owned gradients enter the local optimizer.
Slicing preserves per-parameter optimizer state and handles tensor lengths
that are uneven across ranks. Tied module parameters share a single shard.
Parameters unused on every rank receive no update. Model buffers are replicated.

Use disjoint, equally weighted local batches and call the same sharded
operations in the same order on every rank. Repeated calls to
`sharded:backward` accumulate the local gradient shards. Scale the individual
microbatch losses if the effective batch uses a mean. The method returns a
detached loss. For inference, call `sharded:evaluate(fn, ...)` on every rank.
The callback receives the materialized module and returns one tensor.
Use the ordinary module mode controls to select training or evaluation.

Build the model on CUDA before sharding. Full weights, activations, and
temporary gradients must fit on each GPU during the training call. The
memory savings apply to persistent weights, gradients, and optimizer state
between updates. Global gradient clipping and dynamic loss scaling require
rank-wide decisions.

At an update boundary, each rank can save
`sm.checkpoint.save(rank_path, { model = sharded, optimizer = optimizer })`.
Use distinct paths and restore every rank from the same completed update.
Recreate the sharded module and optimizer before loading. Sharded checkpoints
validate the rank, world size, and model schema.

### Metal runtime validation

The Metal backend keeps tensor storage in shared Metal buffers.
Its allocation policy uses the driver's recommended working-set size as the
default budget when available. `sm.metal.set_memory_limit(bytes)` lowers the
budget for a diagnostic run. Pass `nil` to restore the default.
`sm.metal.stats()` reports current and peak observed driver memory as well as
pressure collections, limit rejections, and command-buffer submissions.

When an allocation would exceed the budget, Snowmoon collects Lua tensors,
finishes the pending batch so it can release its buffer references, and
rechecks the footprint before retrying. On shutdown it releases any
unsubmitted batch. The budget governs Snowmoon's buffer allocations using
the driver's reported footprint. Metal and MPS can also allocate in their
own execution paths.

The smoke suite uses a 128 MiB budget. Its allocator decisions are also
tested on the CPU with a mock driver. Metal shader arguments use one binding
per storage allocation. Pointwise calls map operand layouts to unique bindings,
and matmul uses a shared-input kernel when both operands refer to the same
allocation. Empty reductions dispatch a fill with only an output binding.

The short suite passed on the Apple M1 with Metal API Validation enabled.
The driver footprint peaked at 0.89 MiB during the suite, and the allocator
made no pressure collections. The
[LeNet diagnostic](benchmarks/mnist/metal_parity.lua) then compared eight
updates on real MNIST batches under the same 128 MiB budget. Logits,
gradients, weights, and AdamW moments matched the CPU within the comparison
tolerances. The observed peak was 26.73 MiB, with about 4.9 MiB live at the
end of each update after collection.

A second check restored both devices from the same CPU checkpoint at
update 92, including AdamW moments and the shuffled batch cursor. Updates
93–96 stayed finite and matched the CPU within tolerance. The largest
gradient and weight differences were 2.38e-7 and 2.98e-8. Metal API
Validation was enabled, and observed memory peaked at 28.80 MiB.

The same diagnostic's `--continuous` mode then trained from initialization
through update 96 on the M1 with API Validation and the 128 MiB budget.
All 96 losses stayed finite. Gradients, weights, and AdamW moments also
passed finite-value checks at updates 93 and 96. Driver memory peaked at
127.95 MiB and repeatedly fell after pressure-triggered collection. The
allocator recorded 15 such collections. This run ended before the second
historical failure at update 171.

An extended run reached update 180 in 3.18 seconds with the same budget
and API Validation. Every loss stayed finite. Gradients, weights, and
AdamW moments passed checks at both historical failure updates, 93 and 171.
Driver memory peaked at 127.95 MiB, and 29 pressure collections reclaimed
temporary allocations during training.

The MNIST acceptance run used one epoch of LeNet-300-100, seed 1729,
60 images per batch, and AdamW on both devices. The CPU reference used one
OpenBLAS thread. Metal ran with API Validation enabled and a 45-second
process deadline. Both evaluated the full 10,000-image test split.

| Device | Training mean loss | Test loss | Test accuracy | Training wall time |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0.20652515 | 0.11888269 | 96.34% | 35.01 s |
| Apple M1 Metal | 0.20650543 | 0.11704520 | 96.52% | 19.57 s |

Metal returned to 5.00 MiB after collection at updates 250, 500, 750, and
1,000. The observed training and evaluation peak was 127.95 MiB, with
164 pressure collections. These results cover the FP32 LeNet path with
one seed and include transfer, loss, and diagnostic overhead in training
time. Operator coverage is listed in the
[Apple Metal guide](docs/guide.md#apple-metal).

### ROCm hardware validation

The ROCm preview registers its own device and uses the existing tensor,
autograd, and optimizer layers. HIPRTC derives the kernel target from
the active device, and rocBLAS handles compatible dense matrix layouts.
HIPRTC kernels handle general strided layouts. Tensor allocations use
HIP memory primitives and retire via the synchronizing `hipFree`.

Local verification linked `gfx942` and `gfx1100` code objects with Clang
19, the HIPRTC prelude from ROCm 6.4.3, and AMD's device libraries. The
five kernel argument sizes and alignments matched LuaJIT FFI on both
targets. The real ROCm 6.4.3 HIPRTC API also passed the offline compilation
test for both targets on x86-64 Debian 13 with Debian's GC64 LuaJIT. A CPU
driver shim exercised the FP32 training fixture. The hardware gate is
`make test-rocm-mnist` on an AMD GPU. It runs device parity and bounded
ROCm and CPU training with the same seeded recipe. Test loss must agree
within 0.01 and test accuracy within 0.30 percentage points.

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
