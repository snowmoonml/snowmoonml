# Recommendation step benchmark

`make -s bench BENCH_CASE=dlrm` checks and times a small DLRM-style training
workload. Add `BENCH_DEVICE=cuda` for CUDA. The fixed batch has 64 examples
with 13 dense features and four categorical fields. Each field uses an
embedding table with width 16 and bags of zero to six IDs. Snowmoon packs
each field's flat IDs and offsets for `EmbeddingBag`. The fixture retains
its fixed-width format so the same inputs can be replayed against LibTorch.
Bags share hot IDs across examples and can repeat an ID within one example.

The model projects dense inputs through two linear layers, sum-pools the
embeddings, and computes the ten unique pairwise dot products. A top MLP
predicts one logit per example and trains with binary cross-entropy and
AdamW. Snowmoon evaluates the first top affine transform in feature groups
using existing tensor operations. LibTorch stacks the features, uses a
batched matmul, and concatenates the resulting interaction columns. The
two paths implement the same model. Their different operation groupings
make the reference useful for numerical checks. The synthetic batches
measure framework behavior and do not establish recommendation accuracy.
[Original DLRM implementation](https://github.com/facebookresearch/dlrm/blob/main/dlrm_s_pytorch.py)
· [TorchBench DLRM workload](https://github.com/pytorch/benchmark/blob/main/torchbenchmark/models/dlrm/__init__.py)

## Compare against LibTorch

Set `LIBTORCH` to the root of an unpacked LibTorch SDK. Use a CUDA-enabled
SDK for the CUDA comparison. The benchmark and reference require LuaJIT
and C++ only. From the engine checkout, run the following commands.
[LibTorch installation guide](https://docs.pytorch.org/cppdocs/installing.html)

```sh
make -s luajit
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
cmake -S benchmarks/dlrm -B build/dlrm-reference \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build/dlrm-reference --config Release

results=$(mktemp -d)
"$runner" benchmarks/dlrm/frozen_step.lua capture "$results/fixture.bin"
build/dlrm-reference/dlrm-reference "$results/fixture.bin" "$results/reference.bin" cpu
"$runner" benchmarks/dlrm/frozen_step.lua verify "$results/fixture.bin" "$results/reference.bin" cpu
```

For the GPU comparison, use `cuda` in both commands that take a device.
The fixture supplies identical float32 weights and two distinct batches.
The check compares the dense projection, each pooled embedding, each
interaction, the first top-layer activations, logits, loss, gradients,
updated parameters, and both AdamW moments on each update. The check also
requires exactly zero gradient for every embedding row unused by that batch.

On a mismatch, keep `fixture.bin` and `reference.bin`. The verifier prints
the update, tensor, one-based element index, expected and actual values, and
the tolerances. It stops at the first failing tensor and reports the element
that exceeds its tolerance by the largest proportion, or the first non-finite
element. Run the printed command from the engine checkout with the same
environment to replay both updates directly from the saved files.

On Linux with LibTorch 2.10.0, both consecutive updates passed on CPU and
an A10. The largest absolute errors across the two A10 updates were
`9.83e-7` in forward tensors, `2.98e-8` in gradients, `1.19e-7` in
updated parameters, and `3.73e-9` and `1.46e-11` for the two AdamW moments.
Unused rows had exact zero gradients on both devices.

### Variable batches and hot embedding IDs

Pass `stress` to capture successive batches of 1, 257, and 17 examples.
One field has only empty bags. Two fields concentrate their IDs on one or
two rows. The fourth retains mixed IDs. The check requires exact zero
gradients for unused rows and applies the same forward, gradient, and
weight tolerances as the fixed-batch check. The moment comparison also
accounts for the measured gradient differences carried forward by AdamW.
It propagates those differences per parameter element using the optimizer's
decay coefficients.

```sh
"$runner" benchmarks/dlrm/frozen_step.lua capture "$results/stress.bin" stress
build/dlrm-reference/dlrm-reference "$results/stress.bin" "$results/stress-reference.bin" cpu
"$runner" benchmarks/dlrm/frozen_step.lua verify "$results/stress.bin" "$results/stress-reference.bin" cpu
```

The restart check trains for 32 updates, cycling through batch sizes
1, 257, 17, and 64. It stops a separate run at update 13, reloads in a fresh
process, and compares the restored snapshot, subsequent sparse IDs and
losses, and final model, optimizer, and sampler checkpoint bytes.

```sh
for phase in full first resumed; do
  "$runner" benchmarks/dlrm/checkpoint_replay.lua "$phase" cpu "$results" > "$results/$phase.log" || exit
done
cmp "$results/first.chk" "$results/loaded.chk"
cmp "$results/full.chk" "$results/resumed.chk"
cmp "$results/full.log" "$results/resumed.log"
```

Use `cuda` in the verifier to compare a CUDA run against the CPU reference
above. To repeat the checkpoint check on CUDA, use `cuda` in all three
invocations and an empty output directory.

On macOS CPU and an A10G with CUDA 12.6.3, both cases passed against the
same reference generated with LibTorch 2.9.1 on CPU. In the variable-batch
case, the maximum absolute differences were `3.81e-6` in forward tensors,
`8.34e-7` in gradients, and `1.79e-7` in updated weights. Unused rows had
exact zero gradients on both devices. The fresh-process replay matched
checkpoint bytes and the update trace at updates 14–32 on each device.

The packed `EmbeddingBag` implementation passed both fixture sizes against
LibTorch 2.9.1 on CPU and A10G. Across the fixed and stress runs, the largest
absolute differences were `3.82e-6` in forward tensors, `8.35e-7` in
gradients, and `1.79e-7` in weights. Restarted and uninterrupted packed
runs matched checkpoint bytes and the update trace on each device.

## CUDA profile

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$results/dlrm" "$runner" benchmarks/dlrm/profile.lua
nsys export --type=sqlite --output="$results/dlrm.sqlite" "$results/dlrm.nsys-rep"
sqlite3 "$results/dlrm.sqlite" < benchmarks/shakespeare_char/profile.sql
```

The uninstrumented A10 benchmark measured a median 2.97 ms per update.
One separately captured update issued 242 kernels. The embedding order
and gradient kernels accounted for 1.13 ms of the 1.65 ms summed GPU
kernel time. The ordering kernel alone used 0.72 ms. Each padded field
contains 189 to 195 empty slots out of 384. In that baseline, those slots
used a shared placeholder ID, and backward sorted the placeholder's
token list before adding the zero contributions.

## Embedding implementations and test cases

| Implementation | What applies to Snowmoon |
| --- | --- |
| [PyTorch CUDA Embedding](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Embedding.cu) and [embedding tests](https://github.com/pytorch/pytorch/blob/main/test/nn/test_embedding.py) | PyTorch uses separate small-input and sorted large-input gradient paths. Snowmoon tests padding and repeated IDs on both of its paths and keeps accumulation in token order. |
| [PyTorch EmbeddingBag](https://docs.pytorch.org/docs/2.10/generated/torch.nn.EmbeddingBag.html) and [CUDA source](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/EmbeddingBag.cu) | Pooling directly into one output per bag avoids materializing every embedding vector. Its packed IDs and offsets also give us an independent representation for testing empty bags. |
| [TorchRec](https://github.com/pytorch/tutorials/blob/main/intermediate_source/torchrec_intro_tutorial.py) and [FBGEMM backward kernels](https://github.com/pytorch/FBGEMM/tree/main/fbgemm_gpu/codegen/training/backward) | Table batching and optimizer fusion are experiments for workloads with more fields and larger tables. Measure a single pooled lookup first to establish its contribution. |
| [Keras Embedding](https://github.com/keras-team/keras/blob/master/keras/src/layers/core/embedding.py) and [TensorFlow sparse embedding](https://www.tensorflow.org/api_docs/python/tf/nn/safe_embedding_lookup_sparse) | Keras propagates a zero-ID mask separately. TensorFlow's sparse lookup can return a zero vector for an empty feature. The LibTorch fixture checks pooled values and empty bags directly. |
| [JAX segmented sum](https://docs.jax.dev/en/latest/_autosummary/jax.ops.segment_sum.html) | Repeated IDs, sortedness, and reduction order are separate concerns. Exercise duplicate-heavy and cancellation cases, and check validation after index storage changes. |

The original padded DLRM model passed zero IDs to `Embedding` with
`{ padding_index = 0 }`. Those slots produced zero vectors and were
excluded from backward row groups. The measurements below are from that
padded version. The current benchmark feeds packed IDs to `EmbeddingBag`
and retains input order when accumulating repeated-ID gradients.

### Padding comparison on A10G

Two alternating warmed timing pairs used the same model, seeds, and batches.
The table reports the mean of each variant's two median update timings.
CUDA 12.6 ran both variants on the same A10G.

| Measurement | Placeholder and mask | Padding-aware embedding |
| --- | ---: | ---: |
| DLRM wall time per update | 3.728 ms | 3.383 ms |
| DLRM embedding ordering and accumulation in one Nsight update | 1.133 ms | 0.168 ms |
| DLRM kernel launches in that update | 242 | 234 |
| GPT context-256 wall time per update | 3.571 ms | 3.527 ms |

DLRM update latency fell 9.3% in the paired measurements. Both variants
returned identical printed losses. The smaller GPT timing difference was
within the observed timing spread. The updated workload also passed both
frozen CPU and CUDA updates against the same saved LibTorch results.

### Warmed host and allocator comparison on A10G

Each timing process warmed up for 64 updates, then timed seven windows of
32 updates with a completion fence at the end of each window. Two trials per
policy ran on the same A10G in `auto`, `collect`, `prefill`, `prefill`,
`collect`, `auto` order. `collect` runs Snowmoon's existing two-pass cleanup
once before timing. `prefill` also adds each warmed bin's peak live count
to its free blocks. Automatic Lua GC runs during all three timed variants.
All six runs produced byte-identical losses, weights, gradients, and AdamW
moments after update 288. The separate two-update LibTorch comparison passed.

| Policy | Trial medians (ms/update) | New GPU allocations per 224 updates | Highest reserved memory (MiB) |
| --- | ---: | ---: | ---: |
| Automatic GC | 3.587, 3.805 | 1,186, 1,186 | 24.22 |
| One cleanup before timing | 3.676, 3.563 | 1,165, 1,117 | 25.80 |
| Cleanup and prefilled pool | 3.677, 3.673 | 0, 0 | 36.15 |

Prefilling removed the timed cache misses. The observed timing ranges overlap,
and prefill raised peak reservation by 11.93 MiB. Most misses in the automatic
trials were for capacities of 256 bytes, 4 KiB, and 8 KiB.

The separate 768-update LuaJIT profiles assigned 24.3% of samples to GC
with automatic collection and 25.4% with prefill. Compiled CUDA submission
was the largest sampled stack in both runs. Nsight recorded 234 launches per
update and about 0.67 ms of active GPU work per update in both 24-update
captures. CUDA launch API durations summed to about 1.10 ms/update with
automatic GC and 1.05 ms/update with prefill. These are intervals in the traced
runs. Respectively, 5.28 ms and 4.07 ms of each whole capture lay in pauses
of at least 100 µs before the next correlated CUDA call began. Backward
accounted for 2.54 ms and 3.04 ms of those intervals. The sandbox's gVisor
kernel lacks `perf_event_open`, so Nsight recorded CUDA events and named
phases while LuaJIT provided the host samples.

Run the timing and sampling cases from the engine checkout on an A10G. The
binary snapshots can be compared with `cmp`.

```sh
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for policy in auto collect prefill; do
  "$runner" benchmarks/dlrm/host_profile.lua time "$policy" "$results/$policy.bin"
done
cmp "$results/auto.bin" "$results/collect.bin"
cmp "$results/auto.bin" "$results/prefill.bin"
"$runner" benchmarks/dlrm/host_profile.lua lua auto
```

For an Nsight trace, compile the existing `benchmarks/shakespeare_char/nvtx.c`
against the toolkit's NVTX headers as a shared library. Pass its full path as
the third argument to `host_profile.lua` in `trace` mode. Use `--trace=cuda,nvtx`
and `--capture-range=cudaProfilerApi`, then run
`benchmarks/shakespeare_char/host_gaps.sql` against the exported SQLite file.
The recorded traces and timing TSV are under `build/release-checks/dlrm-host/`.

### Where warmed backward spends host time

The 24-update Nsight capture now marks the gradient computation and the
subsequent publication of leaf gradients. `backward_profile.sql` measures
the union of CUDA API intervals within each range. The residual can include
Lua work, untraced native work, and scheduling delays.

| Policy | Backward section | Host wall time | Inside launch APIs | Inside all traced CUDA APIs | Outside traced CUDA APIs |
| --- | --- | ---: | ---: | ---: | ---: |
| Automatic GC | Compute gradients | 2.503 ms | 0.635 ms | 0.765 ms | 1.738 ms |
| Prefilled pool | Compute gradients | 2.133 ms | 0.631 ms | 0.699 ms | 1.434 ms |
| Automatic GC | Publish gradients | 0.178 ms | 0.054 ms | 0.060 ms | 0.117 ms |
| Prefilled pool | Publish gradients | 0.153 ms | 0.063 ms | 0.063 ms | 0.089 ms |

Times are per update in the captured runs. The uninstrumented comparison
above measures the allocator policies' effect on end-to-end latency. The
gradient computation submitted 137 kernels per update. Matrix pointwise,
flat pointwise, and contiguous reduction kernels accounted for 105 of those
launches and about 0.246 ms of summed GPU execution per update. In the
prefilled trace, 13 pointwise launches per update immediately preceded a
contiguous reduction. Check their tensor dependencies before testing fusion.

In separate 2,048-update LuaJIT runs, the top frame of 408 automatic-GC
backward samples put 25% in enqueue, 26% in the rest of the CUDA backend,
22% in tensor and op planning, 18% in GC, and 8% in autograd. The 434
prefilled samples gave 21%, 27%, 25%, 17%, and 10% respectively. These
samples include the full backward call and are separate from the CUDA API
timings. The traced and untraced snapshots matched byte for byte at update
88 on both policies. The two-update CUDA snapshot also passed against
LibTorch on the same A10G.

Use `check` to create the untraced snapshot. Give `trace` a fourth argument
to write the same state after the capture. The follow-up results are in
`build/release-checks/dlrm-backward-host/`.

```sh
"$runner" benchmarks/dlrm/host_profile.lua check prefill "$results/untraced.bin"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$results/backward" "$runner" benchmarks/dlrm/host_profile.lua \
  trace prefill "$nvtx_library" "$results/traced.bin"
cmp "$results/untraced.bin" "$results/traced.bin"
nsys export --type=sqlite --output="$results/backward.sqlite" "$results/backward.nsys-rep"
sqlite3 -readonly "$results/backward.sqlite" < benchmarks/dlrm/backward_profile.sql
```

### Fused multiply and sum in broadcast backward

Each recommendation interaction multiplies a column by a row. Both gradients
formerly materialized a `64×32` product and reduced it to an operand's shape.
The fused CUDA rule loads both operands using their strides, rounds each
product to float32, and sums in float64 in the same order as the existing
small reduction. It handles one broadcast axis of a nonempty float32 matrix
up to `128×128`. The other cases continue through the general backward rule.
The size limit keeps the serial reduction loop within the measured range.
[NVIDIA transform-reduce](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_reduce.cuh)
· [OpenXLA reduction emitter](https://github.com/openxla/xla/blob/main/xla/backends/gpu/codegen/emitters/reduction.cc)
· [TVM fusion rules](https://github.com/apache/tvm/blob/main/docs/arch/fusion.rst)

| A10G DLRM metric | Separate kernels | Fused |
| --- | ---: | ---: |
| Mean of four trial medians (ms/update) | 3.317 | 3.020 |
| CUDA kernels in gradient computation per update | 137 | 117 |
| Highest reserved memory across timing trials (MiB) | 26.01 | 22.75 |

The integrated path reduced warmed latency by 8.9% and was faster in each
adjacent pair. Timing used the same 64 warmup updates and seven 32-update
windows as the allocator experiment. The eight final training snapshots
matched byte for byte. The trace used a separate prefilled run. Both the
A10G and T4 passed the LibTorch replay and the focused gradient tests,
including offsets, strided or expanded inputs, and empty or large shapes.
The A10G also passed the CUDA fuzz and autograd graph checks and compiled
the base CUDA kernels for `compute_75`, `compute_86`, and `compute_89`.
Raw measurements are under `build/release-checks/dlrm-mul-reduce-engine/`.

The GPT context-256 and keyword-spotting smoke cases also passed CUDA versus
CPU parity. Neither workload launched the new kernel in the checked update.
After 64 warmup updates, four paired trials measured GPT at 3.007 vs 2.959
ms/update and keyword spotting at 1.923 vs 1.953 ms/update. These are means
of trial medians, with the baseline first. The timing windows overlapped in
both workloads, and each workload had the same final loss across all trials.
The individual samples are under
`build/release-checks/dlrm-mul-reduce-regression-warm/`.
