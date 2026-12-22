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

`tests/models.lua` runs a deterministic conformance suite across model
families without downloading datasets: linear regression, an MLP classifier,
a CNN with BatchNorm, an MLP autoencoder, a VAE, LSTM and GRU sequence
classifiers, a non-causal Transformer encoder, and a GAN with alternating
updates. It is part of `make test-ml` and completes in a few seconds on CPU.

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

`make -s bench` checks and times training updates across MNIST, two GPT
context sizes, Speech Commands, a padded speech-to-text batch, and a
recommendation model. Set
`BENCH_DEVICE=cuda` to compare CUDA with CPU. Use `BENCH_CASE` to select
one workload and `BENCH_MODE=check` or `BENCH_MODE=time` to run one phase.
See the [benchmark guide](../benchmarks/README.md).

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
the corpus, recipe, tensor layouts, and optimizer state before applying it.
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
`build/rocks/snowmoon-0.1.0-1.<platform>.rock`. The package contains Snowmoon's
Lua modules and its native DLPack deleters and uses the pinned LuaJIT already
built by this repository.
`make test-rock` installs it into an empty LuaRocks tree and runs the
quickstart and a standalone training project outside the checkout. The
training project registers a custom activation, uses seeded dropout, and
checks that restarting in a fresh process reproduces an uninterrupted run.
On a CUDA Linux host with the CUDA runtime libraries available, use
`make test-rock ROCK_DEVICE=cuda`.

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

`matmul` accepts vectors, matrices, and broadcastable batches. Use explicit extents
with `reshape` on contiguous data. `slice(axis, first, last, step)` uses
one-based inclusive bounds and a positive step. Views share storage.
In-place arithmetic such as `add_` preserves the destination shape and
rejects writes through overlapping expanded views.
`destination:copy_(source)` replaces values between tensors of the same
shape and dtype. It supports different devices and snapshots aliased inputs.

`x:clone()` creates an independent copy and passes gradients back to `x`.
It preserves strides for dense, non-overlapping views and packs other views
into contiguous storage. Use `x:clone({ memory_format = "contiguous" })`
to request a contiguous result.

`x:detach()` returns a new tensor with gradient tracking disabled and the
same storage and version counter as `x`. Use `x:detach():clone()` when
you need an independent snapshot of the values.

`x:to_table()` reads values into nested Lua tables in logical axis order.
Scalars return a single value. Pass `{ flat = true }` for a row-major list,
including a one-element list for scalars. CUDA readback uses one bulk transfer
for a nonempty tensor. `int64` values retain their exact LuaJIT representation.

`sm.indices(values, shape, options)` creates an `int64` tensor by default.
Use `{ dtype = "int32" }` for compact indices that fit. Use signed LuaJIT `LL`
literals for integers outside Lua's safe numeric range. Reading an `int64` element
returns a LuaJIT `int64_t` value, preserving all its bits.

```lua
local x = sm.tensor({10, 20, 30})
local picked = x:gather(1, sm.indices({3, 1, 3})) -- {30, 10, 30}
```

`gather(x, axis, indices)` returns the index shape. The source and indices
must share a device and have the same rank. Outside the selected axis, the
index shape must fit inside the source shape. Index values outside `1..N`
raise an error. Repeated reads add their gradients, using atomic accumulation
on CUDA, where floating-point addition order can vary.

`take_along_axis(x, axis, indices)` uses the same indexing rule and broadcasts
the source and index tensors on the other axes. For example, a `{32, 128}`
source and `{1, 2}` indices at axis `2` produce a `{32, 2}` result.

`sm.nonzero(x)` returns an int64 tensor with shape `{matches, rank}` on the
input device. Each row is a one-based coordinate in logical row-major order.
Boolean true and numeric nonzero values are selected. On CUDA, the exact-size
form reads back the count before it allocates the indices. Use it in eager code.

```lua
local mask = sm.tensor({false, true, false, true}, nil, { dtype = "bool" })
local indices = sm.nonzero(mask):select(2, 1) -- {2, 4}
local positions, count = sm.nonzero(mask, { capacity = 3 })
-- positions has shape {3, 1} and values {2, 4, 0}. count is an int64 scalar tensor with value 2.
```

With `capacity`, the shape is `{capacity, rank}` and the first
`min(count, capacity)` rows contain matches. The full match count stays on
the input device and can exceed capacity. Remaining rows are padded with
zero. Use only valid rows when passing indices to `gather`. The capacity is
a fixed integer when tracing with `sm.jit`.

`scatter(x, axis, indices, source)` returns a copy of `x` with the indexed
elements replaced. `scatter_add` adds each source value to its destination.
The source and index tensors must have the same shape. They follow the
same rank, device, and bounds rules as `gather`, with `x` providing the
destination shape. `x` and `source` must share a dtype.

`scatter` raises if two writes target the same output element. `scatter_add`
accepts repeats and supports `float32` and `bfloat16`. For `bfloat16`, additions
accumulate in `float32` before rounding the result back to `bfloat16`. CUDA
uses atomic additions, so floating-point accumulation order can vary.

`sm.concat({a, b}, axis)` joins tensors along an existing axis. Their ranks,
devices, and other extents must match. Equal dtypes stay unchanged.
`sm.stack({a, b}, axis)` adds an axis to equally shaped tensors and
defaults to axis 1. Both operations promote automatically. `bfloat16` with
`float32` produces `float32`, `int32` with `int64` produces `int64`, and
integer and floating inputs use the floating dtype.

Set `casting = "safe"` to require a lossless conversion. An explicit
`dtype` uses safe casting by default. Set
`casting = "unsafe"` to allow a conversion that may lose precision.
Float-to-integer conversion truncates toward zero. Integer outputs reject
out-of-range values and do not track gradients.

`sm.pad(x, widths, options)` or `x:pad(widths, options)` adds constant padding.
Give one `{before, after}` pair per axis in tensor order. Widths are
non-negative integers. The default fill is zero. Set `value` to another
constant of the input dtype. The result keeps the input's device and dtype.

```lua
local padded = x:pad({ {0, 0}, {2, 4} })
```

`x:split(size, axis)` returns a list of views of the requested size, with
a shorter final view when needed. Pass a size list such as `{2, 1, 3}`
to choose every section explicitly. The sizes must sum to the axis extent.
`x:chunk(count, axis)` always returns `count` views. Earlier views get one
extra element when the division is uneven, and the last views can be empty.
Both operations default to axis 1. Their views share storage and version
counters with the input and work with autograd.

### Check tensors for nonfinite values

`isfinite`, `isnan`, and `isinf` return tensors with dtype `bool`.
`all(axis, keepdim)` and `any(axis, keepdim)` reduce boolean or numeric
tensors, treating nonzero numeric values as true. Omit the axis to reduce
the whole tensor. An empty reduction returns true for `all` and false
for `any`. Reading a boolean element with `get` returns a Lua boolean.

```lua
local all_finite = activations:isfinite():all():get()
local cleaned = sm.where(activations:isfinite(), activations, 0)
```

`sm.tensor` accepts boolean values with `dtype = "bool"`. Use a boolean
tensor as a condition in `where` or as a mask in `sm.nn.cross_entropy`.
Comparisons `eq`, `ne`, `gt`, `ge`, `lt`, and `le` return FP32 masks.
`ne` returns 1 for unordered pairs such as `NaN` compared with `NaN`.

### Apply sigmoid or softplus

`sm.sigmoid(x)` maps each value to a probability. `sm.softplus(x)` computes
`log(1 + exp(x))` with a stable formula for large logits. Both take FP32
tensors, preserve shape, and support backward and JIT on CPU and CUDA.
The same operators are available as `x:sigmoid()` and `x:softplus()`.
Use `x:sigmoid_()` or `x:softplus_()` to write in place under the usual
autograd mutation rules.

### Clamp, square, and reciprocal square root

`sm.clamp(x, minimum, maximum)` and its `clip` alias limit values to a lower
and/or upper bound. Pass `nil` to omit one bound; at least one is required.
Bounds may be numbers or broadcastable tensors, and numeric bounds must not
be reversed or NaN. NaNs in the input propagate. `x:clamp(...)` and
`x:clip(...)` are the tensor-method forms. With numeric bounds, values at or beyond a bound saturate to that bound and
receive zero input gradient at the exact boundary; tensor bounds use
maximum/minimum semantics and split gradients on ties.

`sm.square(x)` returns `x * x`. `sm.rsqrt(x)` returns `1 / sqrt(x)`. Both
have method forms and ordinary autograd behavior. All of these composite
operations work on CPU and CUDA because they are built from registered ops,
and they can be traced by `sm.jit`.

### Common tensor conveniences

Comparison functions `sm.gt`, `sm.ge`, and `sm.ne` complement `lt`, `le`,
and `eq`; they accept tensors or Lua scalars with broadcasting and return
FP32 masks. Methods such as `x:gt(0)` and `x:ne(y)` are available.

`sm.zeros_like(x)`, `sm.ones_like(x)`, and `sm.full_like(x, value)` preserve
the input shape, dtype, and device unless `options` overrides them. `options`
accepts `dtype`, `device`, and `requires_grad`. `sm.rand_like(x, source)` and
`sm.randn_like(x, source)` take an explicit generator or key, sample in
float32, and cast to the requested floating dtype.

`sm.linspace(start, stop, steps, options)` produces evenly spaced values with
both endpoints included. `steps` defaults to 100 and may be zero or one.
The dtype must be floating and defaults to `float32`; `requires_grad` and
`device` are accepted. `x:item()` reads the single value of any one-element
tensor, including a scalar created with `sm.full({}, value)`.

`x:contiguous()` returns `x` when it is already contiguous and otherwise a
contiguous copy in logical order. `sm.flatten(x, start_axis, end_axis)` and
`x:flatten(...)` merge an inclusive one-based axis range (defaults: all axes;
negative end axes count from the right), packing non-contiguous inputs first.
`sm.squeeze(x, axis)` removes extent-one axes and `sm.unsqueeze(x, axis)`
inserts one; both are view operations with autograd and JIT support, and
negative axes count from the right. All of these are useful when porting
PyTorch or JAX code that reshapes attention outputs or flattens convolution
features.

### Activations, containers, and encoder attention

`sm.nn.relu`, `leaky_relu`, `elu`, `selu`, `sigmoid`, and `tanh` are
functional activations; `x:relu()`, `x:leaky_relu(...)`, `x:elu(...)`, and
`x:selu()` are method forms. Parameter-free module wrappers are
`sm.nn.ReLU`, `LeakyReLU`, `ELU`, `SELU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`,
`Softmax`, and `LogSoftmax`. `LeakyReLU` defaults to slope 0.01, `ELU` to
alpha 1, and `GELU` to the tanh approximation; pass `"none"` to `GELU` for
the erf form. All are composed from registry operations and support autograd
and JIT where the primitives do.

`sm.nn.Sequential(...)` accepts layers positionally or as a dense array. It
registers children as `"1"`, `"2"`, and so on, preserves parameter order in
`state_dict` and `named_parameters`, propagates `train()`/`eval()`, works with
`sm.jit` inference, and returns its input when empty. `sm.nn.Identity()`
returns its input. `sm.nn.Flatten(start_axis, end_axis)` flattens after the
batch axis by default using `flatten`; all axes are one-based, and negative
end axes count from the right.

`sm.nn.Attention` accepts `causal = false` for bidirectional encoder
attention. Non-causal layers use the same projections and mask options with
masked softmax over the whole visible context; `padding_mask` and
`attention_mask` still zero blocked rows and propagate gradients correctly.
KV-cache decoding and the tiled-attention path require causal attention.
`layer.causal` records the selected mode.

### Reduce over one or more axes

`sum`, `mean`, `min`, `max`, `var`, `std`, `all`, `any`, and `logsumexp`
accept a one-based axis or a list of distinct axes. Omit the axis to
reduce every dimension. An empty list keeps the input shape and treats each
element as its own group. Pass `keepdim = true` to keep reduced dimensions
at size one. `x:mean({1, 3}, true)` keeps axis 2 and reduces axes 1 and 3
together. `var` and `std` apply the correction to the total size of each group.

`x:cumsum(axis, dtype)` returns a running sum and preserves the shape.
Omit the axis for vectors. Multidimensional inputs require one axis.
`int32` values accumulate into `int64` by default, and other input dtypes
are preserved. Pass a dtype to change the output. Integer sums wrap at the
output dtype's limits. Floating-point prefixes accumulate at higher
precision before rounding each result to its output dtype.

### Select or order tensor values

`x:min(axis, keepdim)` and `x:max(axis, keepdim)` return minimum and maximum
values and preserve the input dtype. Their floating-point gradients split
equally across ties. `x:argmin(axis, keepdim, dtype)` and
`x:argmax(axis, keepdim, dtype)` return the first matching one-based index.
Omit `axis` to reduce the whole tensor in logical row-major order. The
index dtype defaults to `int64`. Pass `"int32"` for compact indices.
Floating-point NaNs propagate for value reductions, and the first NaN
wins for index reductions.

`x:topk(k, axis, options)` returns selected values and their one-based indices,
largest first. Set `largest = false` to return the smallest first.
`x:sort(axis, options)` returns all values and their indices, ascending by
default. `x:argsort(axis, options)` returns just the indices. Set
`descending = true` to reverse the value order for `sort` and `argsort`.
All three default to the last axis and `int64` indices. Pass
`{ dtype = "int32" }` for compact indices. Ties keep the original index order
and NaNs come last in either direction. Gradients through returned values
follow the selected input positions.

### Add probabilities in log space

`x:logsumexp(axis, keepdim)` and `sm.logsumexp(x, axis, keepdim)` reduce
the log of a sum of exponentials. Omit `axis` to reduce the whole tensor,
pass one one-based axis, or pass a list such as `{ 1, 3 }`. An empty list
reduces no axes. `keepdim = true` keeps reduced axes at size one. Empty
reductions and slices containing only `-math.huge` return `-math.huge`.
FP32 and BF16 inputs produce FP32 results.

`sm.logaddexp(a, b)` computes the same quantity elementwise over two FP32
tensors or tensor and scalar operands, with broadcasting. For example,
`sm.logaddexp(log_a, log_b)` adds two probabilities given in log space.

`sm.log1p(x)` and `x:log1p()` compute `log(1 + x)`. `sm.expm1(x)` and
`x:expm1()` compute `exp(x) - 1`. Both preserve small FP32 inputs near zero
and support autograd, JIT, and the standard in-place variants.

### Seeded random tensors

`sm.rand` samples uniform float32 values in `[0, 1)`. `sm.randn` samples
standard normal float32 values. Both take a shape, an explicit generator or
key, and optional `{ device = "cuda" }`.

```lua
local rng = sm.random.generator(1337)
local first = sm.randn({2, 3}, rng)
local saved = rng:state_dict()
local expected = sm.rand({4}, rng)

local restored = sm.random.generator(0):load_state_dict(saved)
local repeated = sm.rand({4}, restored) -- matches expected exactly

local epoch_key = sm.random.fold_in(sm.random.key(1337), 5)
local sample_key = sm.random.fold_in(epoch_key, 42)
local noise = sm.randn({2, 3}, sample_key)
```

`sm.randint(low, high, shape, source, options)` draws integers from
`[low, high)`. It defaults to `int64`. Set `dtype = "int32"` for compact indices
and `device` to choose where to sample. Give large signed bounds as LuaJIT
`LL` literals to preserve every bit.

`sm.bernoulli(probabilities, source)` returns a boolean tensor with the
shape and device of `probabilities`. Use a tensor of probabilities in `[0, 1]`.
`sm.categorical(weights, source, options)` draws one one-based `int64` class
index per distribution. Give finite non-negative weights, with at least one
positive weight per distribution. The last axis contains classes by default.
Set `axis` to change it, `samples` to append an axis of independent draws with
replacement, or `dtype = "int32"` for compact indices.

```lua
local rng = sm.random.generator(12)
local dice = sm.randint(1, 7, {32}, rng)
local mask = sm.bernoulli(sm.full({32}, 0.25), rng)
local labels = sm.categorical(sm.tensor({1, 3, 0, 6}), rng, { samples = 32 })
```

Generator state is a plain Lua table containing the algorithm, version, key,
and next counter position. Save that table at your training checkpoint.
Uniform and normal tensor draws reserve one Philox block per four elements,
including a partial final block. Integer, Bernoulli, and categorical draws
reserve one block per element. Empty draws leave the position unchanged.
A key is immutable.
Using the same key repeats the draw, so derive a new key with `fold_in` for
each logical sample or step. Use LuaJIT `ULL` literals for seeds or IDs
above the exact Lua-number range.

Uniform, integer, Bernoulli, and categorical draws match bit for bit on CPU
and CUDA. The categorical sampler uses a 53-bit uniform draw. Normal draws reproduce
exactly on the same tested backend and configuration. CPU and CUDA normal
draws can differ slightly because the transform uses device math.

`sm.jit` accepts immutable keys as arguments. A new key changes the draw
without retracing at the same input metadata. You can derive subkeys with
`fold_in` during replay, or close over a fixed key for repeatable draws.
On the same device, compiled and eager calls give the same bits for an
identical key and inputs. Mutable generators remain eager-only.

```lua
local noisy = sm.jit(function(input, key)
    local noise_key = sm.random.fold_in(key, 1)
    local noise = sm.randn(input:shape(), noise_key, { device = input:device() })
    return input + noise * 0.01
end)

local batch = noisy(inputs, sm.random.fold_in(sm.random.key(1337), step))
```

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
through their views. `loss:backward()` releases the backward records it
uses. If you need another backward pass through the same computation, use
`loss:backward(nil, { retain_graph = true })` on the earlier call. Pass an
explicit gradient in place of `nil` for a non-scalar result. A subsequent
backward through a consumed intermediate raises an error. If a backward
rule fails after earlier records were released, rerun the forward before
retrying. Fresh forwards can still accumulate into the same parameter
`.grad` fields across
microbatches. When scalar losses share a forward and you want the sum of
their gradients, use `(loss_a + loss_b):backward()`.

### Get the loss and gradients in one pass

`sm.value_and_grad(f)` runs `f` once and returns its single-element loss
tensor followed by a dense gradient array. Like `sm.grad`, it differentiates
every tensor argument by default, returns zeros for unused inputs, and
leaves `.grad` fields alone.

```lua
local function objective(weight, bias, images, labels)
    local logits = images:matmul(weight) + bias
    return sm.nn.cross_entropy(logits, labels), logits
end

local evaluate = sm.value_and_grad(objective, { argnums = { 1, 2 }, has_aux = true })
local loss, gradients, logits = evaluate(weight, bias, images, labels)
optimizer:step_with_grads(gradients)
```

`argnums` accepts a 1-based integer or a nonempty list of distinct positions.
Gradients follow the selected order, so use the optimizer's parameter order
when calling `step_with_grads`. Arguments outside `argnums` pass through to
`f`, including integer labels or Lua values. With `has_aux = true`, the
second result from `f` comes back as a third return value. Only the loss
contributes to the gradients. At the outermost call, the loss and gradient
tensors are detached from autograd.

### Differentiate a gradient

Nest `sm.grad` to take repeated derivatives of a single-element objective.
An enclosing transform records the inner backward operations, so a gradient
can be combined with another tensor before differentiating it. Inside a
transform, the results of `sm.value_and_grad` can also contribute to
the outer derivative.

```lua
local function loss(x) return (x * x * x):sum() end
local first = sm.grad(loss)
local function hessian_vector_product(x, direction)
    return sm.grad(function(value) return (first(value) * direction):sum() end)(x)
end
```

Higher-order reverse mode covers supported tensor arithmetic, matrix products,
broadcasts and views, and softmax and cross-entropy through their composition
paths. It follows each primitive's derivative convention at ties and kinks.
An opaque backward rule such as a custom callback or rematerialized region
raises an error when the enclosing transform would need to differentiate it.

### Compute a directional derivative

`sm.jvp(fn, primals, tangents)` evaluates `fn` once and returns its value
and the Jacobian-vector product in the supplied direction. Pass two dense
lists of equal length. Each differentiated input and its tangent must be
FP32 tensors with the same shape and device. Pass `false` for a fixed
input, such as integer labels. For multiple tensor returns, Snowmoon
returns two lists in return order. An independent FP32 result has a zero
tangent. Discrete and other fixed non-FP32 results have a `false` tangent.

```lua
local function loss(w)
    return sm.nn.cross_entropy(inputs:matmul(w), labels)
end

local value, directional_derivative = sm.jvp(loss, { weights }, { direction })
local gradient, hessian_vector = sm.jvp(sm.grad(loss), { weights }, { direction })
```

The transform composes with `sm.grad` in either order when the operations
involved provide the required derivative rules. `sm.no_grad` controls
reverse-mode recording. Use `:detach()` to stop the forward tangent too.
JIT functions use registry replay so their operators can propagate tangents.
Dropout applies the primal mask to the tangent and advances its generator
once. Operators without a forward rule report an error when given a
tangent-bearing input.

The current scope supports one forward transform at a time. Use functional
`sm.grad` for higher derivatives. In-place writes, custom callbacks, and
rematerialized regions cannot run inside `sm.jvp`.

### Batch a function with `sm.vmap`

`sm.vmap(fn, options)` returns a function that applies `fn` across a
batch. Write `fn` for one example. Its shape queries and reductions see
only the example axes. Snowmoon traces it once per invocation and runs
supported operations on the whole batch.

```lua
local function example_loss(x, label, weight)
    return sm.nn.cross_entropy(x:matmul(weight), label)
end

local batch_loss = sm.vmap(example_loss, { in_axes = { 1, 1, false } })
local losses = batch_loss(inputs, labels, weight)
local weight_grad = sm.grad(function(w)
    return batch_loss(inputs, labels, w):mean()
end)(weight)
```

`in_axes` defaults to `1` for each input. Set it to a 1-based axis or give
one entry per argument. Use `false` for a shared tensor or Lua value.
All mapped inputs must have the same batch length. If every input is
shared, provide `axis_size` explicitly.

`out_axes` defaults to `1`. A single axis applies to every tensor return,
or give one entry per return value. Set an entry to `false` for a result
that does not depend on a mapped input. A fixed result with a numeric
output axis is broadcast across the batch.

Maps can nest. Use `sm.jit(sm.vmap(fn, options))` to reuse the lowered
program, `sm.grad` to differentiate a batched objective, or `sm.jvp` to
differentiate along a batched direction. For independent parameter
gradients, map a parameter tensor with one slice per example and
differentiate the sum of those losses with respect to that tensor.

The traced function must return tensors. Data reads into Lua, in-place
writes, randomness, and `sm.vmap(sm.grad(fn))` are unsupported. When a
mapped operator has no batching rule, Snowmoon raises an error naming it.

### Recompute activations during backward

`sm.remat(fn)` wraps an eager function. Snowmoon saves the tensor
arguments and reruns the function during backward to recover intermediate
activations. Use it around a region whose intermediate tensors take more
memory than its inputs.

```lua
local projection = sm.remat(function(x, weight, seed)
    local activated = sm.nn.gelu(x, "none")
    return sm.nn.dropout(activated:matmul(weight:transpose(1, 2)), 0.2, seed)
end)

local result = projection(inputs, weight, 1337)
result:sum():backward()
```

Pass trainable tensors and all changing inputs as arguments. A region
returns one floating-point tensor and can take tensors, numbers, strings,
booleans, `nil`, and immutable random keys. Pass a seed to dropout and
an immutable key to random tensor draws so replay uses the same draws.
Keep Lua state and captured constants stable between forward and backward.
Remat regions support first-order gradients and reject nested remat,
custom operators, custom backward callbacks, and in-place tensor writes.

`sm.nn.gelu_linear(x, weight, bias)` is an exact GELU followed by a
projection. On eligible FP32 training inputs, it recomputes GELU for
backward. CUDA can reuse a temporary activation buffer across projections
in the same scope. Use `sm.remat_scope("off", fn, ...)` to disable this
choice or `sm.remat_scope("gelu", fn, ...)` to enable it for eligible
projections regardless of their size.

`sm.nn.relu_linear(x, weight, bias)` and
`sm.nn.silu_linear(x, weight, bias)` use the same projection convention.
For eligible eager FP32 calls, backward reconstructs the activation for
the weight gradient. It uses the original preactivation for the input
gradient. Each wrapper enables recomputation by default. Use
`sm.remat_scope("relu", fn, ...)` or `sm.remat_scope("silu", fn, ...)`
to target one activation. JIT and higher-order transforms use the ordinary
activation and matrix multiplication.

`sm.remat_scope("auto", fn, ...)` selects eligible activation projections,
CUDA LayerNorm, and BatchNorm regions when the FP32 activation occupies
at least 1 MiB. To change
the threshold or count the regions it selects, pass
`{ mode = "auto", min_bytes = 2^20, report = counts }` as the first
argument. The table receives counts under `gelu`, `relu`, `silu`,
`layer_norm`, and `batch_norm`.
The specialized GELU projection uses ordinary eager operations when BF16
activation storage is enabled.

### Custom backward rules

`sm.custom_gradient(forward, backward)` returns an eager Lua function.
Forward returns one floating-point tensor with fresh storage relative to
its inputs and an optional flat table of tensors or scalar values for
backward. Pass every differentiable tensor as a positional argument.

```lua
local cube = sm.custom_gradient(
    function(x)
        local squared = x * x
        return squared * x, { squared = squared }
    end,
    function(saved, dy)
        return 3 * saved.squared * dy
    end
)

local x = sm.tensor({2}, {}, {requires_grad = true})
cube(x):backward()
print(x.grad:get()) -- 12
```

Backward receives the saved table and the incoming gradient. Return one
value per forward argument, including explicit `nil` slots for arguments
with no contribution. Gradient tensors must be float32 with the matching
input shape and device. Treat the supplied tensors as read-only, including
their views. Snowmoon checks stored tensor versions before running backward.

### Register a named operator

`sm.register_op("package::name", specification)` returns a callable operator.
`forward` maps `cpu` or `cuda` to functions invoked as `(context, ...)`.
Snowmoon picks the implementation from the device of the tensor arguments.
An optional `backward(saved, dy)` uses the same saved-table and gradient
rules as `sm.custom_gradient`.

```lua
local twice = sm.register_op("example::twice", {
    infer = function(x) return { shape = x:shape(), dtype = x:dtype() } end,
    forward = {
        cpu = function(ctx, x)
            local y = ctx:empty(x:shape(), "float32")
            local input, output = ctx:read(x), ctx:write(y)
            local stride = x:strides()[1]
            for i = 0, x:numel() - 1 do output[i] = 2 * input[i * stride] end
            return y
        end,
    },
    backward = function(_, dy) return 2 * dy end,
})
local x = sm.tensor({1, 2, 3}) -- one-dimensional float32 input for this kernel
local y = twice(x) -- {2, 4, 6}
local compiled = sm.jit(function(value) return twice(value) + 1 end)
local z = compiled(x) -- {3, 5, 7}
```

For native implementations, `ctx:read` gives a read-only pointer and
`ctx:write` gives a writable pointer to a context allocation or a declared
mutable argument. Both point at the tensor's first logical element. Your
kernel must honor its shape, strides, and dtype. Keep the context and raw
pointers within the callback. With `cuda_kernels = { name = source }`, a
CUDA callback can call `ctx:launch_cuda(name, count, args)`. `args` is a
one-element FFI struct array matching the CUDA kernel's single by-value
parameter. Launches use the engine's stream and 128 threads per block.

Registered operators are functional by default. `mutates = {1}` permits
writes to argument 1. If the output shares that storage, declare
`aliases = {input = 1, kind = "view"}` or use `kind = "identity"` when
returning the mutated tensor itself. Calls that mutate tracked inputs
require `sm.no_grad`. Snowmoon updates the shared storage version when a
callback takes a writable native pointer to that storage.

### Replay a custom operator with JIT

Provide `infer(...)` to describe the result during capture. It receives
the same positional arguments as `forward`, without the operator context.
Tensor arguments are symbolic. Use their shapes, dtypes, devices, and
strides in the inference function. The selected CPU or CUDA callback runs
only during replay.

`infer` returns either a symbolic tensor or a plain metadata table. The
table requires `shape` and accepts `dtype`, `strides`, and `offset`.
The defaults are the first tensor's dtype, contiguous element strides,
and zero offset. For an alias, the dtype comes from the declared input
and the offset is relative to that input's first logical element.
For a view, a symbolic return such as `return x:slice(1, 2)` can derive
the metadata from the same view operation used by `forward`.
An identity alias can omit `infer` because its output is the declared
input itself.

Replay runs callbacks in program order, including mutations whose
results are unused. The eager mutation, alias, and autograd checks still
apply. Wrap a compiled call in `sm.no_grad` when it updates tracked
parameters. Replay verifies each output's shape, dtype, device, strides,
and offset against the inference result. Keep metadata independent of
tensor values, and declare every input write and returned input alias.

### Check a custom operator

```lua
local input = sm.tensor({ 0.25, -0.75, 2 })
sm.testing.opcheck(twice, { input })
sm.testing.gradcheck(twice, { input })
```

`opcheck` takes a callable returned by `sm.register_op`. It runs the
eager dispatch on private copies, checks the mutation and alias contract,
and exercises the backward registration when present. Set
`{ backward = false }` for a forward-only case, or `{ backward = true }`
to require a backward rule. Run it with representative inputs on each
supported device, including strided and empty tensors.

`gradcheck` accepts a function with one FP32 tensor result. It compares
each backward Jacobian entry against central finite differences and checks
the zero upstream gradient case. By default all FP32 tensor arguments are
checked. Use `argnums` to select one-based positions. Other arguments
remain fixed. FP32 defaults are `eps = 0.002`, `atol = 0.001`, and
`rtol = 0.003`. Use small inputs, avoid nondifferentiable points, and keep
random draws fixed across probes. Selected inputs need independent,
nonoverlapping storage. Caller-owned input tensors and their gradients
are preserved.

Both return `true` or raise an error. For output values, compare against
a separate reference. Use `sm.jit` with representative inputs to check
the operator's inference metadata and replay behavior.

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

### Choose CUDA training precision

Snowmoon defaults to FP32. Use `sm.matmul_precision` to allow eligible
FP32 matmuls to compute internally with BF16 on Ampere or newer NVIDIA
GPUs. The input tensors and results stay FP32. Shapes or layouts that
cannot use the faster path use FP32 arithmetic. An unsupported GPU raises
an error before the callback runs.

```lua
sm.matmul_precision("bfloat16", function()
    local loss = loss_fn(model(inputs), targets)
    loss:backward()
end)
```

Matmul precision applies while the operation runs, including gradient
matmuls when backward runs inside the scope. An inner `"float32"` scope
can restore full-precision arithmetic for a block. Scopes restore the
previous state when they return or raise an error.

Use `sm.autocast` separately to choose which activations use BF16 storage.
The eager CUDA policy stores contiguous exact GELU, contiguous SiLU, and
fused causal attention probabilities in BF16. Mean returns FP32 inside the scope
unless the caller requests another output dtype. BF16 inputs are widened for built-in
operations that require FP32. In-place operations and custom operator
dispatch follow their usual dtype contracts. Forward
matmul widens a BF16 activation for an FP32 weight by default. With BF16
matmul precision also enabled, it uses a temporary BF16 operand and
recreates its rounded values if backward needs them. Eligible matrix
products in backward can reuse BF16 activation storage when that matmul
mode is active. Backward returns FP32 gradients, and optimizers keep FP32
parameters and state.

```lua
sm.matmul_precision("bfloat16", function()
    local loss = sm.autocast("bfloat16", function()
        return loss_fn(model(inputs), targets)
    end)
    loss:backward()
end)
```

An inner `sm.autocast("float32", fn, ...)` disables automatic storage and
operand casts for that block. Use an explicit FP32 cast if the block takes
an existing BF16 activation and needs an FP32 input. The BF16 activation
policy currently requires Ampere or newer and eager execution.

### Require deterministic CUDA updates

```lua
local loss = sm.cuda.deterministic(function()
    optimizer:zero_grad()
    local objective = loss_fn(model(inputs), targets)
    objective:backward()
    optimizer:step()
    return objective
end)
```

The scope applies to the current Lua coroutine and restores its prior
setting on return or error. `sm.cuda.is_deterministic()` reports whether
the scope is active. Wrap forward and backward together. A cached JIT
function uses the active mode on replay. Activation recomputation
preserves strict execution if it was active at capture or during backward.

CUDA `scatter_add` and `gather` backward accumulate repeated destinations
in input order in this scope. The ordered path uses temporary storage
proportional to the number of updates and destination elements. Custom
operator and custom gradient callbacks on CUDA raise an error naming the
operation. Outside the scope CUDA uses its usual kernel selection.

To reproduce a training run, restore its random generators, model, optimizer,
and data position. Use the same Snowmoon build, GPU configuration, CUDA
toolkit, and precision settings. Snowmoon submits to a single CUDA stream.
Record the mode with the run settings and enter the scope again after
loading a checkpoint.

### Embedding padding

```lua
local sm = require("snowmoon")
local embedding = sm.nn.Embedding(100, 16, 1729, "cpu", { padding_index = 0 })
local pooled = embedding(sm.indices({1, 3, 0, 0}, {2, 2})):sum(2)
```

Embedding takes `int32` or `int64` tensors with IDs 1 through `classes`. The optional fifth argument
above reserves ID 0 for padding. It yields a zero vector and contributes
zero to the weight gradient. The second pooled row in this example is zero.
Other out-of-range IDs raise an error. CUDA excludes padded IDs before
grouping gradients and accumulates repeated real IDs in their input order.

### Pool variable-length embeddings

```lua
local pool = sm.nn.EmbeddingBag(100, 16, { mode = "sum", seed = 1729 })
local ids = sm.indices({ 1, 3, 3, 8 })
local offsets = sm.indices({ 0, 2, 2, 3, 4 })
local pooled = pool(ids, offsets) -- {4, 16}, with an empty second bag
```

IDs select rows numbered 1 through `classes`. Offsets count how many IDs
precede each bag, so they start at 0 and end at the total ID count. Use
one flat `int32` or `int64` tensor for each. Repeating an offset makes an
empty bag, which produces zeros. Repeating an ID contributes once per
occurrence. With `padding_index = 0`, zero IDs are skipped and excluded
from the mean denominator.

`mode = "mean"` is the default. In `"sum"` mode an optional third argument
is a flat FP32 tensor with one weight per ID. Backward computes dense
gradients for the embedding table and gradients for the per-sample weights.
Use `sm.nn.embedding_bag(weight, ids, offsets, options)` with a caller-owned
table and `options.per_sample_weights`. Pooling supports strided inputs,
CPU, CUDA, and JIT, and writes pooled rows directly.

### Initialize weights

```lua
local init = sm.nn.init
local weight = init.xavier_uniform({ 32, 64 }, { seed = 17, requires_grad = true })
local layer = sm.nn.Linear(64, 32, { weight = weight })
init.kaiming_normal_(layer.weight, { seed = 23, mode = "fan_in" })

local rng = sm.random.generator(41)
local recurrent_weight = init.orthogonal({ 64, 64 }, { source = rng })
```

Use `xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`,
or `orthogonal` to create a tensor. Set `device`, `dtype`, or `requires_grad`
to change the default CPU FP32 tensor with gradient recording disabled.
Use the suffix `_` to fill an existing tensor under `no_grad`. This preserves
its identity and gradient setting and increments the storage version.
Layer constructors use their own initializers when no weight is supplied.

Use `seed` or an immutable random key as `source` to reproduce a draw.
Pass a mutable generator as `source` to advance a reusable stream across
layers. Save the generator state alongside a checkpoint to resume that
stream.

Xavier and Kaiming infer fans from the weight layout `{out, in, ...}`.
Use `out_axis` and `in_axis` for other layouts. For example, a Snowmoon
`Conv2d` weight uses `{out_channels, kernel_h, kernel_w, in_channels_per_group}`,
so pass `{ out_axis = 1, in_axis = 4 }`. Use `fan_in` and `fan_out` to specify
effective per-group fans directly. Kaiming uses ReLU gain by default.
Choose `mode = "fan_out"` to scale by the output fan, or pass `gain` directly.
`init.calculate_gain("leaky_relu", slope)` computes a gain from the activation.

Orthogonal initialization flattens every axis except `row_axis`, which
defaults to 1. It returns scaled orthonormal columns for a tall matrix and
scaled orthonormal rows for a wide matrix. QR runs on the CPU, using
OpenBLAS LAPACK when configured and available. CUDA placement transfers the
initialized weights to the device.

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

### Two-dimensional convolution

`sm.nn.Conv2d(in_channels, out_channels, kernel, options)` accepts float32
images shaped `[batch, height, width, channels]` and returns channels-last
output. The kernel, `stride`, `padding`, and `dilation` can each be an integer
or a `{height, width}` pair. Stride and dilation default to 1. Padding adds zeros to both
sides of each spatial axis and defaults to 0. Set `bias = false` to omit
bias. `seed` controls initialization and `device` places the parameters.

```lua
local conv = sm.nn.Conv2d(1, 4, {3, 5}, {stride = 2, padding = {1, 2}})
local features = conv(images) -- [batch, 14, 14, 4] for 28 × 28 input
```

`groups` defaults to 1 and must divide both channel counts. Each group reads
and writes only its own channels. Weights are shaped
`[out_channels, kernel_height, kernel_width, in_channels / groups]`. Set
`groups` to the input channel count for depthwise convolution and choose an
output channel count that is a multiple of it. Dilation spaces the kernel
taps apart. `Conv1d` accepts the same option as one positive integer.
Convolution propagates gradients through the input, weight, and optional
bias. CUDA uses a direct path for contiguous float32 depthwise tensors
with a `3×3` kernel, stride 1, padding 1, and multiplier 1. For dense `1×1`
convolution with stride 1 and no padding, contiguous input goes directly
to matmul as a view. If backward needs that view for the weight gradient,
keep the input and its aliases unmodified until backward completes.

### Temporal convolution

`sm.nn.Conv1d(in_channels, out_channels, kernel, options)` accepts
`[batch, time, channels]`. Its `stride`, `padding`, and `dilation` are
single integers. `groups` defaults to 1 and must divide both channel
counts. Weights are shaped `[out_channels, kernel, in_channels / groups]`.
Set `groups = in_channels` for depthwise convolution and choose an output
channel count that is a multiple of the input channel count. Set
`bias = false` to omit the bias parameter.

### Learned upsampling

`sm.nn.ConvTranspose1d(in_channels, out_channels, kernel, options)` upsamples
`[batch, time, channels]` tensors. `sm.nn.ConvTranspose2d` takes the same
arguments for `[batch, height, width, channels]` tensors. Both return
channels-last tensors with gradients for inputs, weights, and bias.

`stride` and `dilation` default to 1. `padding` and `output_padding` default
to 0. The 2D layer accepts integers or `{height, width}` pairs for the kernel
and spatial options. `groups` defaults to 1 and must divide both channel
counts. Pass `bias = false` to omit bias.

```lua
local upsample = sm.nn.ConvTranspose1d(8, 4, 16, { stride = 8, padding = 4 })
local waveform_features = upsample(temporal_features)
local upsample_image = sm.nn.ConvTranspose2d(8, 4, 3, { stride = 2, padding = 1 })
local larger = upsample_image(image_features, {31, 42}) -- for a 16 × 21 input
```

Each output axis has size `(input - 1) * stride - 2 * padding + dilation * (kernel - 1) + 1 + output_padding`.
On each axis, `output_padding` must be smaller than stride or dilation.
At call time, an explicit length or `{height, width}` overrides
`output_padding`. Each requested extent can range from the size at zero
output padding through that size plus `stride - 1`.

Weights are shaped `[in_channels, kernel, out_channels / groups]` for 1D
and `[in_channels, kernel_height, kernel_width, out_channels / groups]` for 2D.

### Resize spatial tensors

`sm.nn.resize2d(input, { height, width }, options)` accepts HWC and NHWC
tensors on CPU and CUDA and propagates gradients for floating inputs.
Bilinear mode uses half-pixel coordinates with edge clamping by default.
Set `align_corners = true` for corner-aligned bilinear sampling.
`mode = "nearest"` selects the nearest source pixel by its center and
preserves integer labels and boolean masks. Resize runs in eager mode.

### Spatial pooling

`sm.nn.MaxPool2d(kernel, options)` and `sm.nn.AvgPool2d(kernel, options)`
pool float32 images shaped `[batch, height, width, channels]` on CPU and
CUDA. The kernel, stride, and padding each take an integer or a
`{height, width}` pair. The stride defaults to the kernel size and the
padding defaults to zero. Padding on each axis can be at most half of that
axis's kernel size.

Max pooling ignores pad positions and routes the gradient to the first
maximum in row-major order. Average pooling includes padded zeros in its
divisor by default. Set `count_include_pad = false` to divide by the number
of valid pixels. Gradients add together when pooling windows overlap.

### Volumetric convolution and pooling

`sm.nn.Conv3d(in_channels, out_channels, kernel, options)` accepts float32
volumes shaped `[batch, depth, height, width, channels]`. Use the depth axis
for time when passing video clips. The kernel, `stride`, `padding`, and
`dilation` each accept an integer or a `{depth, height, width}` triple.
Stride and dilation default to 1, and padding defaults to 0. `groups` defaults
to 1 and must divide both channel counts. The weight shape is
`[out_channels, kernel_depth, kernel_height, kernel_width, in_channels / groups]`.
Set `bias = false` to omit bias.

`sm.nn.MaxPool3d(kernel, options)` and `sm.nn.AvgPool3d(kernel, options)`
preserve channels and use the same spatial ordering. They default to the
kernel size for stride. Set `ceil_mode = true` to include a final partial
window. Max pooling accepts `dilation` and routes gradients to the first
maximum. Average pooling accepts `count_include_pad = false` to divide by
the valid input count, or `divisor_override` to supply the denominator.

```lua
local stem = sm.nn.Conv3d(3, 16, {3, 7, 7}, {
    stride = {1, 2, 2}, padding = {1, 3, 3}, bias = false,
})
local features = stem(clips)
local clip_summary = sm.nn.AdaptiveAvgPool3d(1)(features)
```

### Pool to a fixed output size

`AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `AdaptiveAvgPool3d`, and
`AdaptiveMaxPool3d` take an output size as a scalar, pair, or triple.
A scalar applies the same size to every spatial axis. Leave an axis unset
in the size table to preserve its input extent. For example,
`sm.nn.AdaptiveAvgPool2d({ [2] = 7 })` preserves the height and returns width 7.
Inputs and outputs use the same batched channels-last layouts as ordinary pooling.
Uneven bins can overlap. Backward adds every contributing bin gradient.
All four layers support CPU, CUDA, and JIT replay.

### Run an LSTM or GRU

```lua
local lstm = sm.nn.LSTM(8, 16, { seed = 17 })
local first, hidden, cell = lstm(first_chunk)
local second, next_hidden, next_cell = lstm(second_chunk, hidden, cell)

local gru = sm.nn.GRU(8, 16, { seed = 17, bias = false })
local sequence, final_hidden = gru(input)
```

Both sequence layers run a single forward direction. Inputs are FP32 tensors
shaped `{batch, time, input_features}`. Outputs are shaped
`{batch, time, hidden_features}`, and every state is shaped
`{batch, hidden_features}` on the input device. The default state is zero.
Pass both states to an LSTM to continue from an earlier chunk. A GRU takes
only its hidden state. An empty time axis returns an empty sequence and the
initial state. Call `:detach()` on state at a chunk boundary to stop gradients
from crossing it.

`LSTMCell(input_features, hidden_features, options)` and
`GRUCell(input_features, hidden_features, options)` take one
`{batch, input_features}` step and return only the updated state. All four
constructors accept `seed`, `device`, and `bias`. The bias defaults to enabled.
State is owned by the caller.

Weights are stored as `weight_ih` and `weight_hh`, in rows of hidden units per
gate. Bias vectors use `bias_ih` and `bias_hh`. The gate order is input, forget,
candidate, output for LSTM and reset, update, candidate for GRU. The GRU applies
reset after the recurrent affine transform. The parameter layout matches
PyTorch's cells and the first forward layer of its sequence modules.

### Register module buffers

Use buffers for named tensors the module owns outside its parameter list.
For example, running statistics are persistent by default. Set
`persistent = false` for tensors the module can reconstruct from its
configuration, such as generated position IDs.

```lua
layer:register_buffer("running_mean", running_mean)
layer:register_buffer("position_ids", ids, { persistent = false })

for name, tensor, persistent in layer:named_buffers() do
    print(name, tensor:dtype(), persistent)
end
```

`named_buffers()` includes both kinds of buffer and walks registered children.
`parameters()` supplies the separate parameter list for optimizers.
Module state includes the parameters and persistent buffers.

### Set the module training mode

`model:train()` and `model:eval()` set the stored mode recursively on the
model and its registered children. Use `model:call(options, ...)` to select
a mode for one forward pass. Nested layers inherit an explicit mode from
the enclosing call and can override it for their own subtree. The stored
mode applies when there is no explicit mode in scope.

```lua
model:train()
local logits = model(train_images)
local predictions = sm.no_grad(function()
    return model:call({ training = false }, validation_images)
end)
local next_logits = model(next_train_images)
```

Custom layers can read the resolved mode with `self:training_mode()`.
It returns `true`, `false`, or `nil` if no mode was set. Gradient recording
is controlled independently with `sm.no_grad`. Set the desired mode after
loading a checkpoint.

### Compile a module

Pass a module directly to `sm.jit`. The compiled function specializes
for the active modes of the model and its registered children. It reads
the current parameters and buffers on every call, including after an
optimizer step or state restore.

```lua
local forward = sm.jit(model)
model:train()
local logits = forward(train_images)

model:eval()
local predictions = sm.no_grad(forward, validation_images)
```

Use `sm.jit(model, { training = false })` for a compiled entry point with
an explicit mode. Like `model:call`, it leaves the stored mode alone.
Register each child, parameter, and buffer the compiled forward uses.
Keep other Lua configuration fixed for the lifetime of the compiled function.

In a custom module, `self:update_buffer("name", value)` writes a
registered buffer with gradient recording disabled. During capture it
records the update, which runs in program order on each replay. Ordinary
in-place operators remain unavailable during capture. Mode-dependent
layers remain unavailable inside `sm.remat`. Pass an immutable random
key as a forward argument to compile a module that uses Dropout.

### Drop activations during training

```lua
local drop = sm.nn.Dropout(0.2, { seed = 17 })
local masked = drop(activations)
local saved = drop.generator:state_dict()
local predictions = drop:call({ training = false }, activations)

local restored = sm.nn.Dropout(0.2)
restored.generator:load_state_dict(saved)
local next_masked = restored(activations) -- matches the next call to drop
```

`Dropout(probability, options)` defaults to probability 0.5 and starts in
training mode. A training call zeroes selected elements and scales the
survivors by `1 / (1 - probability)`. Evaluation returns the input tensor
directly. Evaluation, zero probability, and empty inputs leave the generator
unchanged. The module accepts FP32 and BF16 on CPU and CUDA.

Each module has a Philox generator. Provide `{ seed = ... }` to reproduce
its stream, or `{ generator = rng }` to share a caller-owned stream. Save
the generator state separately from the module's tensor state for exact
training resume. You can also call `drop(x, key)` or `drop(x, rng)` to use a
different stream for one training forward. Reusing an immutable key repeats
the mask. Use `sm.random.fold_in` with a step or sample ID for a new mask.
Backward reuses the forward mask and leaves the generator unchanged.

For a fixed-mode JIT or remat region, write `sm.nn.dropout(x, probability, key)`.
For module Dropout, `sm.jit(drop)(x, key)` follows the module's mode,
uses the explicit key in training, and passes the input through in evaluation.
The functional form always applies dropout and also accepts an explicit
generator in eager mode. When passing an unsigned 32-bit integer seed, it
uses the original seeded FP32 mask.

### Normalize channels with BatchNorm

`sm.nn.BatchNorm(channels, options)` normalizes the final axis of a tensor
with at least two dimensions, such as `{ batch, height, width, channels }`.
Training uses the current batch and requires at least two values per
channel. Evaluation uses the saved running statistics. Select the mode
on the layer, the enclosing model, or the forward call before using it.

The options are `device`, `epsilon` (default `1e-5`), `momentum` (default
`0.1`), and `affine` (default `true`). Momentum is the weight of the new
batch statistics in the running averages. Training normalizes using the
population variance and updates the running variance using the sample
variance. Each training forward updates the averages, including each
microbatch in an accumulated optimizer update. A momentum of zero keeps
the running statistics fixed.

The running mean starts at zero and the running variance starts at one.
Both are persistent FP32 buffers. The affine parameters are FP32 and the
output preserves the input dtype for FP32 and BF16 inputs. BatchNorm
updates its buffers once per compiled training forward. Evaluation
reads the latest buffers without writing them.

Use `sm.remat_scope("batch_norm", fn, ...)` to reduce saved activation
memory for first-order BatchNorm training, in eager code or with
`sm.jit(model)`. Backward reconstructs the normalized activation from
the input and two per-channel tensors saved by that forward. Later
batches and mode switches leave those saved statistics intact. Running
statistics are updated by the original training forward only.

```lua
local forward = sm.jit(model:train())
local logits = sm.remat_scope("batch_norm", forward, images)
sm.nn.cross_entropy(logits, labels):backward()
```

### Normalize each sample with GroupNorm or InstanceNorm

`sm.nn.GroupNorm(channels, { groups = n })` normalizes each sample over the
spatial positions and channels in each group. The group count must divide the
channel count. `sm.nn.InstanceNorm(channels)` uses one group per channel.
GroupNorm accepts batched inputs with at least two dimensions. InstanceNorm
expects batched spatial inputs such as `{ batch, time, channels }` or
`{ batch, height, width, channels }` with at least two spatial values.

The channel axis defaults to the last axis. Use `axis = 2` for channels-first
input. Both layers use the current sample's population variance in training
and evaluation. Statistics and affine arithmetic use FP32, then the output
returns to the input dtype. The default `epsilon` is `1e-5`.

GroupNorm defaults to affine scale and bias. InstanceNorm defaults to no
affine parameters and accepts `affine = true`. With affine enabled, use
`bias = false` for scale only. The modules name their per-channel parameters
`weight` and `bias` and accept provided tensors with those names. `device`
and `dtype` control the parameter device and dtype.

```lua
local norm = sm.nn.GroupNorm(32, { groups = 8 })
local normalized = norm(features)

local channels_first = sm.nn.InstanceNorm(32, { axis = 2, affine = true })
local from_weights = sm.nn.group_norm(features, { groups = 8, weight = weight, bias = bias })
```

The functional forms are `sm.nn.group_norm(x, options)` and
`sm.nn.instance_norm(x, options)`. They apply only the affine tensors
supplied in `options`. Pass those tensors as arguments to the function
you compile with `sm.jit`.

### Capture and restore module state

`model:state_dict()` returns a plain table of independent tensors keyed by
dotted name. Keep this table to restore the model later with
`model:load_state_dict(saved)`. Loading checks all keys, shapes, and dtypes
before updating the existing tensors in place.

`model:state_view()` returns the same keys with detached tensors that share
the model's storage. Later updates are visible through those tensors, and
in-place writes through them also change the model. Both methods use the
first parameter name for a tied tensor, or the first persistent buffer name
if the tensor has no parameter name. Register distinct state tensors on
separate storage so their values can be restored independently.

## Training examples

### Load an indexed dataset

`sm.data.batches(source, options)` makes one pass over a finite source.
The source supplies `size` and `get_batch(indices)`. Snowmoon passes a dense
array of one-based indices to `get_batch`, which returns the batch values
in the requested order. The source owns decoding, padding, and device placement.

```lua
local loader = sm.data.batches(training, { batch_size = 128, seed = 9138 })
for inputs, targets in loader do
    train_step(inputs, targets)
end
```

By default, the loader reads one sample per batch in sequential order and
keeps a partial final batch. A `seed` from 1 through 2147483646 enables a
deterministic shuffle without replacement. Use `drop_last = true` for full
batches only. For a new epoch, construct a new iterator with that epoch's
seed. The shuffled iterator keeps an index permutation in memory.

To resume mid-epoch, implement `source:fingerprint()` and return a stable
nonempty string identifying the dataset contents, sample order, and decoding
recipe. Save the loader alongside the model and optimizer after a completed
update. Reopen an equivalent source and construct the loader with the same
settings before loading. Restoring the cursor calls no batch readers. A
failed batch read leaves the iterator at that batch.

### Resume a sequential data stream

```lua
local source = sm.data.lines("records.txt")
local loader = sm.data.stream(source, { batch_size = 64 })
local lines = loader()
sm.checkpoint.save("run.chk", { model = model, optimizer = optimizer, data = loader })
source:close()
```

For resume, open the equivalent source, build the loader with matching
options, and load it alongside the model and optimizer. The next batch
starts at the saved cursor. `drop_last = true` omits a partial final
batch. Specify `collate = function(records) ... end` and a stable
`collate_id` to decode, pad, or place tensors on a device.

A custom sequential source implements `initial_cursor()`, `read(cursor)`,
and `fingerprint()`. Give each function a `self` argument. `read` returns
one record and the next cursor, or `nil` at EOF. A cursor contains plain
checkpoint data. Include any decoder or ordering state needed to reproduce
the next record. An optional `validate_cursor(cursor)` raises on invalid
state during restore. The source must be able to read again from a supplied
cursor, since errors leave the loader at the previous batch boundary.

The local line reader saves a byte offset and reads forward from there.
By default it fingerprints the entire file with bounded memory when opened,
so identical content can move paths and edited content is rejected on restore.
For a source whose content identity is verified externally, pass
`{ fingerprint = stable_id }` to skip that scan. Keep source files immutable
while reading. The default fingerprint detects accidental content changes.

### Prefetch input batches

```lua
local loader = sm.data.prefetch(descriptors, {
    map = "project.load_batch",
    map_id = "training-decode-v1",
    workers = 2,
})
for inputs, targets in loader do
    train_step(inputs:to(device), targets:to(device))
end
loader:close()
```

The source is a checkpointable loader such as `sm.data.batches` or
`sm.data.stream`. Have it produce lightweight descriptors, such as paths,
record IDs, or source records. The module named by `map` must return a
function. Each worker calls that function on one source batch, so file
reads and CPU decoding in the mapping function can overlap training.
Stock prefetch workers run separate LuaJIT processes on macOS and Linux.
Move returned CPU tensors to CUDA in the training process.

Each worker can have one batch outstanding. Results are yielded in source
order. Save the prefetch loader as the data component after an optimizer
update. Its checkpoint records the source state at the last delivered
batch. Restart regenerates pending work and can use a different worker count.
Keep the mapping reproducible from its inputs and update `map_id` when
changing the decoding or augmentation recipe. For randomized transforms,
derive keys from stable sample or batch IDs.

After a worker error, retry restarts from the last delivered batch. Call
`close()` if leaving the loop early. The loader stops workers at EOF.
The source loader is owned by the prefetch loader while it is in use.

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
mean loss from `[batch, classes]` logits and an `int32` or `int64` vector of
one-based class indices. Create the targets with `sm.indices`. Both optimizers
expose `zero_grad()` and `step()`.
`step(rate)` overrides the learning rate for one update. Use
`optimizer:state_dict()` to snapshot its kind, settings, and an ordered state
entry for each tensor in `optimizer:parameters()`. For AdamW, each initialized
entry contains `step`, `first`, and `second`. Restore the snapshot with
`optimizer:load_state_dict(state)` on an optimizer built with the same
parameter order and settings. Save the model weights and training progress
alongside the optimizer state when writing your own checkpoint.

SGD, AdamW, RMSprop, and Adagrad accept an array of parameter groups. Every group has a
`params` array and can override the constructor settings. The script decides
which tensors belong to each group.

```lua
local optimizer = sm.optim.AdamW({
    { params = { layer.weight } },
    { params = { layer.bias }, weight_decay = 0 },
}, { lr = 1e-3, weight_decay = 0.1 })
```

`step(rate)` overrides the rate for groups that inherit `lr`. A group with an
explicit `lr` keeps its configured rate. Save the optimizer and its model
together with `sm.checkpoint.save`. The loader matches state by model
parameter path and checks group membership, settings, and learning rate
inheritance. When saving an optimizer by itself, recreate its parameter order
before loading.

### Train with RMSprop or Adagrad

```lua
local optimizer = sm.optim.RMSprop(model:parameters(), {
    lr = 0.001, alpha = 0.95, momentum = 0.9, centered = true,
})
optimizer:zero_grad()
loss:backward()
optimizer:step()
```

Both take dense FP32 parameters and gradients and run on CPU and CUDA.
They support parameter groups, `step(rate)`, and `step_with_grads`.
A parameter without a gradient keeps its state and step count.
For both optimizers, `weight_decay` adds a scaled parameter to the
gradient before updating the accumulator. `maximize = true` reverses the
objective gradient before adding that penalty.

RMSprop keeps a moving squared-gradient average with smoothing factor
`alpha` (default 0.99). Centering adds a mean-gradient buffer and uses
the gradient variance. Roundoff below zero is clamped to zero before
taking the square root. Momentum adds a buffer of normalized updates.
The current learning rate scales this buffer after the momentum update.

Adagrad keeps a cumulative sum of squared gradients. Its optional
`lr_decay` divides the current rate by `1 + completed_parameter_updates * lr_decay`.
The first update uses the full rate.

Both default to `lr = 0.01` and `initial_accumulator_value = 0`.
RMSprop defaults to `eps = 1e-8` and Adagrad to `1e-10`. Their default
denominator is `sqrt(v) + eps`, as in PyTorch. Use `eps_in_sqrt = true` for
`sqrt(v + eps)`, as in Keras and Optax defaults. When matching another
recipe, also compare its starting accumulator, learning rate, weight decay,
and RMSprop momentum convention.

Save the optimizer alongside the model in a checkpoint to restore per-parameter
counters and accumulator tensors. Recreate matching settings and group
membership before loading.

### Classify tokens or pixels

`sm.nn.cross_entropy(logits, targets, options)` interprets the last axis
as classes. Set `axis` to a different one-based class axis for a
channels-first layout. Integer class IDs match the logits shape with that
axis removed. Floating-point probability targets match the full logits
shape, with a distribution over classes per token or pixel. Gradients flow
to floating-point targets when they track gradients. Use `targets:detach()`
for a fixed target distribution from a second model.

`label_smoothing` in `[0, 1]` mixes either target representation with a
uniform distribution. Boolean and FP32 masks have the logits shape with
the class axis removed. `ignore_index` applies to integer IDs. The default
mean excludes masked or ignored entries and returns zero when all entries
are excluded. `reduction = "none"` returns one loss per token or pixel.
FP32 and BF16 inputs both produce an FP32 loss. Use `validate_targets = true`
in eager mode to check active probability targets for finite values in
`[0, 1]` and unit row sums. On CUDA the check synchronizes to report errors.

`class_weight` takes one coefficient per class. `sample_weight` takes one
coefficient per token, pixel, or example, with the same shape as the mask.
Supply finite, nonnegative FP32 or BF16 weights on the logits device. Both
are treated as fixed coefficients.

Class weights scale the corresponding terms in the target distribution
after label smoothing. Sample weights scale the resulting loss for each
example. With `reduction = "mean"`, the default
`normalization = "weight_sum"` divides by the total effective weight.
For each example, its effective weight is the sample coefficient times the
target-weighted sum of class coefficients. With no class weights, the class
factor is one. A zero denominator returns zero.

`normalization = "active_count"` divides by the number of examples that
pass the mask and `ignore_index`, including examples with zero weight.
Both modes omit masked and ignored examples. The normalization option
controls the divisor for `"mean"` and `"parts"`. `"sum"` and `"none"`
return the weighted sum or per-example values. `reduction = "parts"`
returns two FP32 scalar tensors on the input device. They hold the loss
sum and the divisor before any zero-denominator handling.

```lua
local loss = sm.nn.cross_entropy(logits, targets, {
    class_weight = class_weight,
    normalization = "active_count",
})
```

### Regress values and match distributions

`sm.nn.mse_loss(predictions, targets, options)` computes squared error.
`sm.nn.l1_loss(predictions, targets, options)` computes absolute error.
`sm.nn.huber_loss(predictions, targets, options)` uses half the squared
error up to `delta` and grows linearly with slope `delta` past that point.
Set `delta` for Huber to change the transition from its default of `1`.
These functions require matching input shapes and compute in FP32 from
FP32 or BF16 inputs. Use `expand` to make intentional broadcasting explicit.

```lua
local loss = sm.nn.huber_loss(predictions, targets, { delta = 0.5 })
loss:backward()
```

`sm.nn.kl_div(log_predictions, targets, options)` computes the KL divergence
from the target distribution to the predicted distribution. Supply normalized
log probabilities for predictions and probabilities for targets. Set
`log_target = true` if the targets are also log probabilities. Classes occupy
the last axis by default. Use `axis` to set a different one-based class axis.
Classes with zero target mass contribute zero and receive zero gradient.

```lua
local log_predictions = sm.nn.log_softmax(student_logits)
local loss = sm.nn.kl_div(log_predictions, teacher_probabilities:detach())
```

These losses default to `reduction = "mean"`. Regression averages over
elements and KL averages over distributions after summing along the class axis.
Use `"none"` for each element or distribution, `"sum"` for a scalar total,
or `"parts"` for the scalar sum and count used by `accumulate_gradients`.

### Measure accuracy and IoU across batches

Use `sm.metrics.accuracy{ top_k = 3 }` for top-k accuracy or
`sm.metrics.iou{ num_classes = 4 }` for macro intersection over union. Call
`metric:update(logits, targets)` for each batch and `metric:compute()` to
read the result. `metric:reset()` clears the accumulated counts. Logits
use the last class axis unless `axis` is supplied. For precomputed integer
predictions, supply `num_classes` and use top-1. `ignore_index` is a constructor
option. An update can also take `{ mask = mask }` with a target-shaped bool
or FP32 tensor.

IoU supports `average = "macro"`, `"micro"`, and `"none"`. Macro averages
classes with a nonempty union. `"none"` returns a list in class order with
zero for absent classes. An empty metric returns zero, or a list of zeros
for per-class IoU. A CUDA update reads back counts, which synchronizes once
per batch.

### Schedule learning rates

Use `sm.optim.schedules.warmup_cosine`, `cosine_decay`, or `step_decay`
to create a function that takes the number of completed optimizer updates.
Call it once per update, after any gradient accumulation. Save the schedule
settings and completed update count with the run to reproduce its rates.

```lua
local rate = sm.optim.schedules.warmup_cosine{
    peak_lr = 1e-3,
    min_lr = 1e-4,
    warmup_steps = 100,
    total_steps = 5000,
}

optimizer:step(rate(completed_updates))
```

`total_steps` includes warmup. The curve reaches `peak_lr` at
`warmup_steps` and holds `min_lr` from `total_steps` onward. A zero-length
warmup starts at the peak. For `cosine_decay`, use `initial_lr`, `min_lr`,
and `decay_steps`. For `step_decay`, use `initial_lr`, `step_size`, and
an optional `gamma` (default `0.1`). A custom Lua function can be used in
the same way.

### Train on binary or multilabel targets

Use `sm.nn.binary_cross_entropy_with_logits(logits, targets, options)` with
raw logits and same-shaped floating-point targets in `[0, 1]`. This works
for both hard labels and target probabilities. `weight` scales the whole
element loss and `pos_weight` scales its positive term. Each may broadcast
to the logits shape. The default `mean` divides by the element count. For
uneven microbatches, request `reduction = "sum"` and divide each microbatch
loss by the total number of elements in the effective batch. [DLRM comparison](../benchmarks/dlrm/README.md)

### Clip gradients and step

Use `sm.optim.accumulate_gradients(parameters, batches, objective)` for
one update across uneven microbatches. Supply a function that returns the
next batch or `nil` at the update boundary. The objective receives that
batch and returns its scalar loss sum and a nonnegative weight. The weight
may be a number or an FP32 scalar tensor independent of gradients.

```lua
local mean, gradients = sm.optim.accumulate_gradients(optimizer:parameters(), next_batch, function(batch)
    return sm.nn.cross_entropy(model(batch.inputs), batch.targets, {
        ignore_index = -100,
        reduction = "parts",
    })
end)
if gradients then
    local clipped = sm.optim.clip_by_global_norm(gradients, 1)
    optimizer:step_with_grads(clipped)
end
```

The helper backpropagates each loss sum in its own graph, then divides the
combined gradients by the total weight. It returns the mean loss, a
gradient array in parameter order, and the total weight. The array uses
`false` for unused parameters. A zero total weight returns `0, nil, 0`
so the caller can skip the update. Parameters and loss sums share one
device, and existing `.grad` values are independent of the result.
The objective must decompose into microbatch loss sums. BatchNorm and
objectives that compare examples across a batch still need their own
batching rules.

After the final backward call for an update, use one parameter list to set
the scope of the global L2 norm. Clipping returns the norm before scaling.

```lua
local norm = sm.optim.clip_grad_norm_(optimizer:parameters(), 1)
optimizer:step()
```

The in-place form ignores missing gradients and counts repeated parameter
objects once. It requires separate storage for each active gradient and
validates all inputs before changing any gradient. `max_norm` is finite
and non-negative. A non-finite gradient norm raises an error.

For explicit gradients, use a dense array in `optimizer:parameters()` order.
Use `false` to skip a parameter. Both optimizer forms allow an optional
learning rate override and use the same optimizer state.

```lua
local gradients = { sm.grad(loss)(unpack(optimizer:parameters())) }
local clipped, norm = sm.optim.clip_by_global_norm(gradients, 1)
optimizer:step_with_grads(clipped)
```

The functional form returns a new array and reuses unchanged tensors. It
creates detached tensors for scaled gradients. `step_with_grads` sources its
gradients from the array and leaves the parameter `.grad` fields untouched.
Clipping is an eager operation. On CUDA its returned norm is read back as a
Lua number.

### Save and resume a training run

Bind stable names to modules, tensors, optimizers, random generators, batch
iterators, and script-owned state. Save after a completed update and pass the same names
when loading into a newly constructed run.

```lua
local progress = { update = 0, next_sample = 1 }

function progress:state_dict()
    return { update = self.update, next_sample = self.next_sample }
end

function progress:prepare_load_state_dict(saved)
    local update, next_sample = saved.update, saved.next_sample
    assert(type(update) == "number" and update >= 0 and update % 1 == 0)
    assert(type(next_sample) == "number" and next_sample >= 1 and next_sample % 1 == 0)
    return function() self.update, self.next_sample = update, next_sample end
end

local components = { model = model, optimizer = optimizer, rng = rng, progress = progress }
sm.checkpoint.save("run.chk", components)
-- In a fresh process, recreate the bindings and load before the first update.
sm.checkpoint.load("run.chk", components)
```

The checkpoint stores plain tables, strings, finite Lua numbers, booleans,
and tensors. Loading checks component names and tensor shapes and dtypes.
The synchronous writer reads a module's tensors directly and stages CUDA
data for disk as it writes. Save between updates so the values stay stable
until the write finishes.
Custom components validate and stage their state in
`prepare_load_state_dict` without changing live state. The returned function
should only apply the prepared state. Snowmoon runs those functions after
all components pass validation. For a custom sampler, check the dataset
identity and sampler settings during preparation.

Each checkpoint is published atomically. Pass `{ overwrite = true }` as
the third argument to `save` to replace an existing file. Tensor destinations
can be on CPU or CUDA. Exact continuation depends on the training recipe and
runtime configuration. The named checkpoint format uses little-endian tensor
bytes. The Shakespeare CLI saves its embedded settings, recipe, and validation
score alongside the named model and optimizer components.

Use `sm.checkpoint.load_weights("run.chk", model)` to initialize a model from
the `model` component of a full checkpoint or a model-only file. Loading
requires matching names, shapes, and dtypes. Construct a fresh optimizer for
the new run.

Use `sm.checkpoint.save_weights("model.safetensors", model)` to export weights
and `sm.checkpoint.load_weights("model.safetensors", model)` to import them.
Safetensors supports F32, BF16, I32, I64, and BOOL. Pass
`{ float16 = "float32" }` when importing F16 tensors into an FP32 model. For explicit renaming
or layout conversion, read the named tensors with `sm.checkpoint.read_tensors`
and pass the converted state to `model:load_state_dict`.

For a sharded model, pass `"model.safetensors.index.json"` to `load_weights`,
`read_tensors`, or `with_tensors`. Keep the shards at the paths listed in the
index, relative to the index file. Snowmoon validates the tensor names against
the listed shard headers before reading tensor data. `read_tensors` and
`with_tensors` return the index metadata for sharded weights. Export weights
with a `.safetensors` file path.

To build a model directly from Safetensors, let its constructor accept
a tensor reader. `with_tensors` reads only the named tensors requested by the
constructor. `Linear`, `Embedding`, `LayerNorm`, and `RMSNorm` can register
supplied weights directly. The tensors retain their gradient tracking.

```lua
local function build(read)
    local weight = read and read("tokens.weight", { shape = { 256, 64 }, dtype = "float32" })
    if weight then weight:requires_grad_() end
    local tokens = sm.nn.Embedding(256, 64, { weight = weight })
    local head = sm.nn.Linear(64, 256, { weight = tokens.weight, bias = false })
    return sm.nn.Module(function(self, ids) return self.head(self.tokens(ids)) end)
        :register_module("tokens", tokens):register_module("head", head)
end

local model = sm.checkpoint.with_tensors("model.safetensors", build)
local optimizer = sm.optim.AdamW(model:parameters())
```

`build()` also initializes this model from scratch. Both paths tie the
embedding to the output projection through one tensor object, so the
optimizer updates it once.

### Decode with a KV cache

Create one `sm.nn.KVCache` per attention layer and decoding batch. It allocates
space up to `capacity` and accepts projected keys and values in
`[batch, heads, time, depth]` order. `heads` counts KV heads, so grouped-query
attention can use fewer KV heads than query heads. `value_depth` defaults to
`key_depth`, and `dtype` defaults to `"float32"`.

```lua
local cache = sm.nn.KVCache({ batch = 1, heads = 2, key_depth = 64, capacity = 512 })
local y = sm.no_grad(function()
    local offset = cache:length()
    local q = sm.nn.rope(query, { position_offset = offset })
    local k = sm.nn.rope(key, { position_offset = offset })
    return sm.nn.scaled_dot_product_attention(q, k, value, { cache = cache })
end)
```

Pass the current token chunk on each call, starting with the prompt. Cached
attention applies causal masking automatically. The queries, keys, and values
must contain the same number of new tokens. The optional `attention_mask` and
`bias` use the current queries and the full populated key prefix. Cache length
advances after a successful call. Use `cache:truncate(n)` to keep the first
`n` tokens or `cache:reset()` to start another prompt using the same buffers.
Each row of a batch advances by the same number of tokens. Keep the cache with
the model and sequence that produced its keys and values.

For the built-in causal `sm.nn.Attention` layer, call
`layer(input, { cache = cache })` inside `sm.no_grad`. That shortcut accepts
dense chunks. Use the projected-tensor API above for explicit masks or RoPE.

### Sample tokens from logits

`sm.sample_token(logits)` picks the highest-scoring token. Pass a generator
or random key as `source` to sample. Each vocabulary row produces one 1-based
token ID, with the vocabulary axis removed. The axis defaults to the last
dimension and the output dtype defaults to `"int64"`. Pass `dtype = "int32"`
to use narrower indices.

```lua
local rng = sm.random.generator(1337)
local options = { source = rng, temperature = 0.8, top_k = 40, top_p = 0.9 }
local token = sm.sample_token(last_logits, options)
```

Sampling scales the logits by inverse temperature, keeps the `top_k` highest
scores, then keeps the smallest sorted prefix whose probability reaches
`top_p` within those candidates. Ties favor lower token IDs. `top_k = 0` and
`top_p = 1` disable their filters. Sampling defaults to temperature `1` when
you supply a source or request filtering. `temperature = 0` or `top_k = 1`
selects greedily and leaves the generator's position unchanged. Stochastic
sampling consumes one draw per vocabulary row. Use `-math.huge` to mask a
token and keep at least one finite logit in each row.

### Exchange tensors through DLPack

Use `sm.to_dlpack` and `sm.from_dlpack` with a native library in the same
process. The default ABI is `DLManagedTensorVersioned`. Pass `legacy = true`
for a library that uses `DLManagedTensor`. DLPack supports Snowmoon's FP32,
BF16, INT32, INT64, and boolean tensors with nonnegative element strides.

```lua
local handle = sm.to_dlpack(sm.tensor({ 1, 2, 3 }))
local tensor = sm.from_dlpack(handle)
```

For a native consumer, pass `handle:take()` to its importer and let it call
the deleter. An untransferred handle releases its allocation when collected
or when you call `handle:close()`. For a native producer, cast its managed
tensor pointer to `void *` using LuaJIT FFI and pass it to `sm.from_dlpack`.
Specify `legacy = true` for an untyped pointer to the legacy ABI. A successful
import consumes the pointer. An import that raises leaves it with the caller.

Exports produce independent CPU snapshots, including when the Snowmoon tensor
is on CUDA. Imports copy by default to the producer's device. Pass
`device = "cpu"` or `device = "cuda"` to choose the destination. CUDA imports
accept pointers on Snowmoon's active CUDA device and synchronize the transfer
before releasing the producer. Pass `copy = false` for a read-only CPU view.
Its views keep the producer's storage alive. Keep all other aliases read-only
for the lifetime of the shared storage.

`make install` includes the native export bridge. From a checkout, `make
dlpack-native` builds it for `bin/snowmoon run`.

### Export an inference graph to ONNX

Load the weights and set your model to evaluation mode before export. Give
`sm.export_onnx` a forward function or callable module and one example tensor
per input, in argument order. The export stores weights in the `.onnx` file
and uses ONNX opset 18.

```lua
model:eval()
sm.export_onnx("classifier.onnx", model, { sm.zeros({ 1, 784 }) }, {
    input_names = { "images" },
    output_names = { "logits" },
})
```

The file specializes to the example input shapes and dtypes. Use a forward
function with supported tensor operations, fixed shapes, and valid 1-based
indices for embedding or gather inputs. The exporter covers FP32 arithmetic,
matmul, common activations, reductions, views, embedding and gather, plus the
operations used by SmolLM2's full-sequence forward. Pure Lua decisions on
shapes and other static configuration are resolved during capture. Export
through the default FP32 precision policy. An unsupported operation or a
branch that reads tensor values fails before the file is published.

Pass `{ overwrite = true }` to replace an existing file. The
[SmolLM2 ONNX check](../benchmarks/smollm2/README.md#onnx-export) shows how to
verify it in ONNX Runtime using its C++ SDK.

### Fine-tune with LoRA

Load the pretrained weights into the base model, then attach adapters before
creating an optimizer or compiling the model. `targets` accepts exact module
paths from `model:named_modules()` or `"all-linear"`, which includes every
`sm.nn.Linear` in the model. For a single `sm.nn.Linear`, omit `targets`.

```lua
sm.nn.lora.attach(model, {
    targets = { "encoder.query", "encoder.value" },
    rank = 4,
    alpha = 8,
    dropout = 0.05,
    seed = 1337,
})
local optimizer = sm.optim.AdamW(sm.nn.lora.parameters(model), { lr = 3e-4 })
```

Each adapter adds `(input × Aᵀ) × Bᵀ` scaled by `alpha / rank` to the
projection. Alpha defaults to the rank. `B` starts at zero, so the initial
forward pass has the base model's output. Dropout defaults to zero and follows
the model's training mode. `attach` freezes the base parameters in place and
keeps shared weight objects intact. The adapter tensors are FP32.

Use `sm.checkpoint.save_adapter("adapter.safetensors", model)` to save the
two factors for each target and the adapter settings in one file. Load the
same base weights into a fresh model and call
`sm.checkpoint.load_adapter("adapter.safetensors", model)` to recreate the
adapters. Loading also updates a matching set of already attached adapters
in place. The file uses Snowmoon's adapter layout and carries only the adapter
weights and configuration. For training continuation, save the optimizer and
training state in a full checkpoint. With dropout, pass an explicit
`generator = sm.random.generator(seed)` to `attach` and include that generator
as a checkpoint component to restore its position.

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
and AdamW. Set `causal = false` on `sm.nn.Attention` for a bidirectional
encoder; `tests/nn/attention_encoder_test.lua` covers masked non-causal
attention, gradients, JIT, and an encoder classification task. Set `GPT_STEPS`
for a shorter check. The Modal launcher accepts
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

Use `--init-from build/shakespeare.chk` to reuse its weights for a new run.
The example starts at update zero with a fresh optimizer, data cursor, and
dropout RNG. A Shakespeare training checkpoint must use the same character
vocabulary as the new corpus. `--init-from` also accepts a Safetensors file or shard index.
When using a portable weights file, use the character-to-token mapping that
was used for training.

The original positional Shakespeare command continues to serve the benchmark
launchers.

On Ampere or newer, set `SNOWMOON_CHAR_ATTENTION=tiled` and
`SNOWMOON_CHAR_MATMUL=bfloat16` to train this recipe with native tiled
attention. Validation uses the eager FP32 path. Resume with the same
attention setting so the checkpoint recipe matches.

Use `--remat gelu` for selective GELU projection replay or `--remat auto`
for the size-based policy. The default is `--remat off`. If you resume a
saved run, keep its remat mode.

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

## Comparison with PyTorch and JAX

Snowmoon matches the common eager training surface used by PyTorch and JAX
programs: dense tensors and views, broadcasting, reverse-mode autograd and
selected higher-order/forward-mode transforms, `vmap`, custom gradients and
operators, `Module` state management, convolution/pooling/normalization,
recurrent cells, causal and bidirectional attention, losses, optimizers with
parameter groups and schedules, gradient clipping/accumulation, mixed
precision, checkpointing, DLPack, ONNX export, and JIT replay.
`tests/models.lua` exercises simple through composite training loops on CPU,
and the existing reference tests compare numerical gradients and full model
forward/backward results with LibTorch where available.

Important conventions when porting code:

- Indices, axes, and class labels are one-based. Image and sequence tensors
  are channels/last-axis oriented (`{batch, height, width, channels}` and
  `{batch, time, features}`), while convolution weights keep output-first
  shapes and recurrent cell weights match PyTorch's gate layout.
- Devices are selected at construction time (`{ device = "cuda" }`) rather
  than by mutating a module afterward. Random draws require an explicit
  `sm.random.generator` or immutable key; use `fold_in` for reproducible
  logical subkeys.
- Optimizers use Snowmoon's documented defaults; save named state with
  `sm.checkpoint` and validate tensor names, shapes, and dtypes on load.
- `sm.jit` is a replay compiler over eager operations, not a Python-level
  source translator. Keep Lua control flow driven by shapes or static values
  and use `sm.where` for tensor-driven choices.

Deliberate gaps still worth knowing when choosing Snowmoon for a new project:
there are no general linear-algebra decompositions (`svd`, `qr`, `eigh`,
`inv`, `solve`) or complex/named `einsum` notation; high-level Transformer
encoder/decoder containers are not built in (compose `Attention` or
`scaled_dot_product_attention` with `Sequential`/`Module`, as the encoder test
does); recurrent layers are single-layer and unidirectional (stack modules
for depth or bidirectionality); modules do not expose an in-place `to(device)`
migration; optimizers cover SGD, AdamW, RMSprop, and Adagrad but not coupled
Adam, LBFGS, or Adamax; classification metrics cover accuracy/top-k and IoU
plus audio word error rate/CTC metrics rather than a broad metric library;
and distributed execution targets data-parallel/sharded single-host training
rather than multi-node tensor/pipeline parallelism. These are documented
scope choices and candidates for follow-up work, not silent failures: extra
convenience helpers such as `clamp`, activations, containers, non-causal
attention, and like constructors are covered by tests in `make test-ml`.

## Apple Metal

On an Apple silicon Mac, select `device = "metal"` for FP32 training with
supported operations. An installed macOS LuaRock includes the native bridge.
`sm.metal.is_available()` checks whether the bridge can open a GPU.

```lua
local sm = require("snowmoon")
local available, reason = sm.metal.is_available()
assert(available, reason)
local x = sm.tensor({ 2, 3 }, nil, { device = "metal", requires_grad = true })
local loss = (x * x):sum()
loss:backward()
print(x.grad:get(2))
```

The verified training path includes Linear, ReLU, indexed cross-entropy,
and AdamW. Supported tensor operations include FP32 elementwise math,
matmul, views, reductions, and transfers. Use `to("cpu")` for work that
needs operations or dtypes outside the Metal subset. CPU reads wait for
pending GPU work. Use `sm.metal.synchronize()` before stopping a timer
and `sm.metal.stats()` to inspect the driver's memory footprint.

From the checkout, run `MTL_DEBUG_LAYER=1 make test-metal` to build the
bridge and run the GPU suite with Metal API Validation. See the
[Metal validation notes](../DESIGN.md#metal-runtime-validation) for
the memory budget and MNIST results.

## AMD ROCm preview

The ROCm implementation selects the first GPU visible to HIP on x86-64
Linux. It loads HIP, HIPRTC, and rocBLAS from the system loader. Set
`SNOWMOON_ROCM_LIB_DIR` to the directory containing all three libraries
when they are outside the loader's search path.

Use `device = "rocm"` for tensors. `sm.rocm.is_available()` checks the
runtime and libraries, `sm.rocm.info()` reports the GPU and HIP runtime
version, and `sm.rocm.synchronize()` waits for queued work.

The preview implements FP32 tensor arithmetic, reductions, matmul, and
indexed cross-entropy for a Linear and ReLU classifier with AdamW. It uses
integer tensors for labels and exposes FP32 training through the ordinary
Snowmoon APIs. Hardware validation is pending.

```sh
make test-rocm
make test-rocm-compile ROCM_ARCH=gfx942
sh examples/mnist/fetch_mnist.sh
make test-rocm-mnist
```

`test-rocm` needs a supported AMD GPU. The compile check needs HIPRTC
and AMD's device libraries. It compiles for the named architecture
without opening a GPU.

`test-rocm-mnist` runs the device suite before training LeNet-300-100 for
one epoch on ROCm and CPU. Both runs use the same seed and evaluate all
10,000 test examples. The limits are 0.01 for test loss and 0.30 percentage
points for accuracy. GNU `timeout` allows 60 seconds for device parity
and 180 seconds per training run. Set `MNIST_DATA` to use a different
dataset directory. On a slow host, set `SNOWMOON_OPENBLAS` to the path
of a shared OpenBLAS library to speed up the single-threaded CPU reference.

## CUDA verification

On a Linux machine with an NVIDIA GPU of compute capability 7.5 or newer, a compatible driver,
and CUDA 12.x or 13.x libraries, run `make test-cuda`. Snowmoon selects the
newest complete set of CUDA runtime, NVRTC, and cuBLAS libraries supported
by the driver. To select a specific installation with the launcher, use
`snowmoon doctor --cuda-lib-dir DIR --require-cuda`. The CUDA suite runs the same op and
autograd suites on CUDA and checks host transfers, pointwise fusion, and
allocator accounting.
NVRTC selects a target for the active GPU. Bfloat16 matmul uses the CUDA
fallback kernel on Turing and can use cuBLAS on Ampere and newer cards.
`make test-cuda-compile` checks that NVRTC can compile the kernels on a Linux
CPU machine with CUDA 12.x or 13.x NVRTC installed.

For replicated training, see [CUDA data parallel training](../DESIGN.md#cuda-data-parallel-training).
For rank-local weights, gradients, and optimizer state, see [CUDA sharded training](../DESIGN.md#cuda-sharded-training).
Run `make test-cuda-distributed` on Linux with two visible NVIDIA GPUs and
NCCL 2.19 or newer. The suite compares replicated and sharded AdamW updates
with single-GPU references, checks sharded checkpoint restore, and measures
live bytes held by each rank between updates.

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

```lua
sm.memory.set_limit(12 * 2^30) -- Optional 12 GiB cap on Snowmoon's CUDA pool
local report = sm.memory.snapshot()
print(report.pool.reserved_bytes, report.device.free_bytes)
sm.memory.set_limit(nil) -- Remove the cap
```

The cap includes live allocations, rounding, and cached blocks. Lowering
it trims unused blocks as needed and raises an error if live allocations
cannot fit. CUDA context memory, cuBLAS workspaces, and other allocations
outside Snowmoon's pool are accounted for separately by the driver.
`snapshot()` reports pool counters, cached and live block counts by size,
and device-wide available and total bytes. `stats()` reads the pool
counters without a driver query. Both report cache hits, device allocations
and frees, bytes returned to the driver, pressure collections and retries,
and requests rejected by the pool cap.

Snowmoon reuses compatible cached blocks before requesting device memory.
On a miss, it estimates headroom from a driver sample refreshed after
256 MiB of pool growth or shrinkage. If the request would exceed that
estimate or the pool cap, Snowmoon collects Lua garbage, checks for a
matching block again, and trims cached blocks as needed. The driver may
still reject an allocation, in which case Snowmoon can reclaim and retry.

`sm.memory.empty_cache()` synchronizes CUDA and returns cached blocks to
the driver. Each block backs one allocation, so a live view keeps its
entire backing block allocated. Live bytes, peak values, and the
retry count are preserved. The call is a no-op before CUDA allocation.
For manual cleanup, complete the model's `sm.memory.scope(...)` before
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
