# Snowmoon

Snowmoon ML is a LuaJIT machine learning project with a native notebook kernel.
See [DESIGN.md](DESIGN.md) for the milestones and implementation rules.

The kernel is derived from xeus-lua at upstream commit
`757dc51`. The launcher and interpreter are adapted locally under the
upstream BSD-3-Clause license. The interpreter uses the LuaJIT C API.

## Snowmoon ML development

From the repository root, run `make test-ml` with Git, GNU Make, and a C
compiler on a 64-bit macOS or Linux host. This builds the pinned upstream
LuaJIT with GC64, prints its version, and runs the Lua tests. The checkout
and installation live under `build/luajit/`. From the repo root the pinned
interpreter can load the tensor API. Pass flat values in row-major order and
an optional shape. Tensor indices and dimension numbers start at one.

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

[The example](examples/mlp_mnist.lua) composes `sm.nn.Module`, `Linear`, and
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
same seeded validation windows before and after training.

```sh
make tiny-gpt
make tiny-gpt GPT_DEVICE=cuda
```

The example uses `sm.nn.Embedding`, `LayerNorm`, causal `Attention`, `gelu`,
and AdamW. Set `GPT_STEPS` for a shorter check. The Modal launcher accepts
`--plan-gpt`, `--prepare-gpt`, and `--run-gpt`. Its CPU image downloads and
verifies the corpus before the GPU sandbox starts.

### Train a keyword spotter

The Speech Commands v0.02 example trains a temporal Conv1d classifier on
one-second clips. It builds log-mel features on the CPU once and keeps the
archives, WAVs, and features under `build/speech-commands/`.

```sh
make kws-features
make kws KWS_STEPS=128
make kws KWS_DEVICE=cuda KWS_STEPS=128
```

Training uses class-balanced sampling. Validation reports top-1 and mean
per-class accuracy. Run a fixed training recipe with `KWS_EVAL=test` to
score all 4,890 official test clips against the published 88.2% top-1
baseline. [Speech Commands evaluation protocol](https://arxiv.org/html/1804.03209#S7.SS1)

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
decoding run on the host.

The 512-update CPU baseline scored 99.94% WER on all 2,620 test utterances.
This is close to the 100% WER of an empty transcript.

`sm.nn.ctc_loss(logits, targets, lengths, blank)` takes float32 logits
shaped `[batch, time, classes]`, one array of one-based labels per sample,
and optional valid frame counts for padded batches. The blank defaults to
class 1. The loss averages the negative log likelihood across the batch,
dividing each sample's loss by its target length or one for an empty target.
`sm.nn.ctc_decode(logits, lengths, blank)` returns greedy token sequences.
`sm.data.word_errors(reference, hypothesis)` returns the edit count and
reference word count so callers can compute corpus-level WER.

### CUDA verification

On a Linux machine with an Ampere or newer NVIDIA GPU, a compatible driver,
and CUDA 12.x runtime libraries, run `make test-cuda`. It runs the same op and
autograd suites on CUDA and checks host transfers, pointwise fusion, and
allocator accounting.
`make test-cuda-compile` checks that NVRTC can compile the kernels on a Linux
CPU machine with the CUDA 12.x NVRTC library installed.

```lua
local sm = require("snowmoon")
local available, reason = sm.cuda.is_available()
assert(available, reason)
local x = sm.tensor({1, 2, 3}, nil, {device = "cuda"})
print((x * 2):to("cpu"):get(3)) -- 6
print(sm.memory.stats().allocated_bytes)
```

`to(device)` copies tensor values and keeps the gradient path across the
transfer. `sm.memory.stats()` reports CUDA block allocations, cached and
reserved bytes, peak allocation, and allocation-pressure retries.

#### Modal one-shot check

`node examples/modal_cuda.cjs --plan` builds the local test bundle and runs the
CPU tests. It needs no Modal credentials. For the remote steps, use Node 22+
and a configured [Modal SDK profile](https://modal.com/docs/sdk/js/latest#configuration).
Set `MODAL_PROFILE=default` to select a profile named `[default]` explicitly.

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

## Local build

Install C99 and C++17 compilers, CMake 3.24+, xeus 6.2+, xeus-zmq 4.x,
pkg-config, libgd, and OpenSSL. The kernel uses the same pinned LuaJIT as
the ML library. If your other dependencies live outside standard search paths,
pass their installation prefix to CMake.

```sh
make luajit
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/dependencies
cmake --build build
ctest --test-dir build --output-on-failure
```

The kernel entry point is `build/snowmoon-kernel -f connection.json`.
The client provides a standard Jupyter connection file.

## Run in the browser

Enable the optional C++ bridge on a POSIX host. CMake fetches a pinned
CivetWeb release for HTTP and WebSockets. The bridge exchanges signed
Jupyter messages with the kernel over ZeroMQ. The build uses the native
toolchain and requires the ZeroMQ and OpenSSL development libraries.
The browser uses a [pinned adaptation of upstream editor components](third-party/editor-notice.txt).
Node and pnpm are used to build the browser assets.

```sh
make luajit
pnpm --dir bridge/web install --frozen-lockfile
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/dependencies -DSNOWMOON_BUILD_BRIDGE=ON
cmake --build build
./build/snowmoon-bridge
```

Open `http://127.0.0.1:8765`. Run the starter cells in order, or use
**Run all** to run them in the current session. **Notebook options** offers
**Restart and run all** for a fresh session. Each browser tab starts its own native LuaJIT
process on the first run. Cells can run without a fixed execution deadline.
**Stop** ends a running cell by restarting the LuaJIT state. Resetting or
closing the tab also discards the kernel state.

The bridge listens on IPv4 loopback and accepts WebSockets only from
its own origin. Use it to run trusted local code. The notebook supports
Lua syntax highlighting, Markdown cells, JSON and image outputs, and light
and dark themes. Use **Shift+Enter** to
run a cell, or **Escape** then **Tab** to move focus out of a cell editor.
Editing a cell marks its previous results and affected downstream results
as **Stale**. An edited cell that has yet to run shows **Edited**.
The browser, C++ bridge, and native LuaJIT kernel are the only runtime
components.

## Notebook files

Use **Open** to load Jupyter `.ipynb` notebooks containing Lua and
Markdown cells. Use **Save**, **Ctrl+S**, or **⌘S** to save. **Notebook
options** contains **New notebook**, **Save As**, and export commands.
Chromium can save directly to a chosen file and autosave after edits when
write access is available. Other browsers use file upload and download.
An external disk edit pauses autosave. Use **Save As** to keep a copy.

Snowmoon keeps a browser draft for recovery. After a reload, **Open** or
**Save** lets you select a file again. Opening a notebook restores its
cells and recorded outputs without running Lua. **Export .ipynb**
downloads an editable copy. **Export HTML** downloads a static report
with rendered Markdown, Lua source, and supported text and image outputs.
Live widgets are recreated by running their Lua cells.

## Existing-folder workspace

Start the bridge with an existing project folder:

```sh
./build/snowmoon-bridge 8765 --workspace "/path/to/project"
```

Open the sidebar from the button beside the Snowmoon logo, then select **Project files**.
Click a folder or breadcrumb to navigate, or filter the current folder by name. Use **Import files**
to add files to the current subfolder, **Copy** for a relative path, or
click a file to download it. Imports preserve existing files with the same
name. Symbolic links are skipped by the file browser. The list refreshes
after a cell runs, and **Refresh** picks up changes made in Finder or
another editor.

Every kernel in that bridge process starts in the chosen project folder.
For example, `io.open("data/input.csv")` resolves relative to that
folder, regardless of which notebook you opened. The file browser stays
within the selected folder. Trusted Lua code runs with your usual OS
file permissions. To reopen a project, start the bridge with the same
folder.

Each process owns one persistent LuaJIT state. `print`, `io.write`,
`io.stdout:write` and `io.stderr:write` publish notebook streams. Syntax
and runtime errors are sent back as error replies. A single expression or
an explicit `return` displays scalar and tensor results. For example, set
`x = 2 + 3` in one cell and run `x * 10` in the next to display `50`.
The build finds Snowmoon ML through the source checkout, including when
cells run in a separate project folder. Stdin, code
completion, and interrupts that preserve LuaJIT state are outside the
current scope.

The C++ test runner sends requests to the same xeus interpreter class the
kernel uses. Lua fixtures contain the language-level assertions.

## Rich output

Use `require("snowmoon")` for the ML library. Returning a tensor publishes a
bounded preview with shape, dtype, device, and values. The preview is saved
with the notebook and included in HTML exports.

```lua
local sm = require("snowmoon")
local matrix = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
return matrix:transpose(1, 2)
```

Call `snowmoon.display(mime_type, payload)` in a cell. JSON is parsed into
structured Jupyter output. For images, the payload is an already base64-encoded
PNG or JPEG. A client can choose how to render the output.

```lua
snowmoon.display("application/json", [[{"kind":"line","values":[3,2,1]}]])
-- snowmoon.display("image/png", base64_png)
```

`snowmoon.plot(values, title)` draws a line plot. Pass a Lua array of finite
numbers and an optional title. The horizontal axis uses Lua's one-based
indices. The kernel renders a PNG in native C using libgd. Snowmoon includes
the image in `.ipynb` files and HTML exports.

```lua
snowmoon.plot({0.81, 0.57, 0.39, 0.28}, "Training loss")
```

## Slider

```lua
gain = snowmoon.slider("Gain", 0, 10, 1, 3) -- label, min, max, step, initial
-- In a later cell:
print(gain:get())
gain:set(5)
```

The built-in browser frontend sends changes over a Jupyter comm and
updates its readout when Lua changes the value. Labels identify sliders
within a session, so rerunning the defining cell preserves the value.
Rerun downstream cells to use the new value.
