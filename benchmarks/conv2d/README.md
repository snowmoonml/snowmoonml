# MNIST convolution replay

The fixture takes six seeded batches of eight real MNIST images from the
existing IDX loader. The model uses a non-square `Conv2d`, ReLU, and a
linear classifier with cross-entropy and AdamW. LibTorch runs a matching
convolution with the fixture's initial weights and images. Snowmoon checks
the logits, loss, input gradient, parameter gradients, and updated parameters.

Build the pinned LuaJIT with `make luajit` and prepare the MNIST IDX files
under `build/mnist`. Set `LIBTORCH` to an unpacked CPU LibTorch SDK. Run
these commands from the engine checkout.

```sh
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
results=$(mktemp -d)
c++ -std=c++17 -O2 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  benchmarks/conv2d/libtorch.cpp -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -lc10 -o "$results/conv2d-reference"
"$runner" benchmarks/conv2d/mnist_step.lua capture "$results/fixture.bin" build/mnist
"$results/conv2d-reference" "$results/fixture.bin" "$results/reference.bin"
"$runner" benchmarks/conv2d/mnist_step.lua verify "$results/fixture.bin" "$results/reference.bin" cpu
for phase in full first resumed; do
  "$runner" benchmarks/conv2d/mnist_step.lua "$phase" "$results/fixture.bin" "$results" cpu > "$results/$phase.log" || exit
done
cmp "$results/first.chk" "$results/loaded.chk"
cmp "$results/full.chk" "$results/resumed.chk"
cmp "$results/full.log" "$results/resumed.log"
```

Use `cuda` in the verifier to run Snowmoon on CUDA against the same CPU
reference. To repeat the restart on CUDA, use `cuda` for all three phases
and a separate empty directory for their output.

macOS CPU and an A10G with CUDA 12.6.3 matched the LibTorch 2.9.1 CPU
reference. Loss matched exactly. The largest absolute errors across the
two devices were `2.09e-7` for logits, `3.73e-9` for input gradients, and
`5.96e-8` for parameter gradients and updated weights. Restarting after
update three reproduced the remaining losses and final checkpoint bytes
on both devices.

## Pooling in the same CNN

The `pool` variant inserts padded max pooling and average pooling after
the ReLU. The average excludes padded pixels. Use an empty result directory,
append `cpu pool` to the Lua capture, verify, and restart commands above,
and append `pool` to the C++ reference command. To verify CUDA or run a
CUDA restart, pass `cuda pool` to those Lua commands.

The pooled CNN matched the LibTorch 2.9.1 CPU reference on macOS CPU and
the A10G. Across the two devices, the largest differences were `2.38e-7`
for loss, `2.09e-7` for logits, `3.73e-9` for input gradients, and
`5.96e-8` for updated weights. On each device, resuming after update three
reproduced the remaining losses and final model and AdamW state exactly.

## Grouped and depthwise convolution

The `depthwise` variant adds a `3×3` depthwise convolution with multiplier
2 and a `1×1` pointwise convolution to the same MNIST fixture. Use an empty
result directory and append `depthwise` to the LibTorch reference command.
Append `cpu depthwise` to the Lua capture, verify, and restart commands.
Use `cuda depthwise` for the Snowmoon verification and restart on CUDA.

The variant passed on macOS CPU and an A10G against the LibTorch CPU
reference. The maximum differences across both devices were `2.39e-7`
for loss, `2.54e-7` for logits, `5.59e-9` for input gradients, and `5.96e-8`
for parameter gradients and updated weights. The fresh-process restart
reproduced the remaining losses and final checkpoint bytes on each device.

### Matched CUDA training timings

The separate benchmark runs a depthwise `3×3`, ReLU, and pointwise `1×1`
block with 64 channels at `56×56`. Both engines use channels-last float32,
the same input and weights, SGD, and the same TF32 policy. Each process
warms up for 12 steps and times another 30 synchronized steps. The timing
includes forward, backward, and optimizer updates. Memory figures are
each engine's allocator counters and exclude allocations outside its pool.

```sh
c++ -std=c++17 -O2 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  -I"$CUDA_HOME/include" benchmarks/conv2d/depthwise_libtorch.cpp \
  -L"$LIBTORCH/lib" -Wl,--no-as-needed -Wl,-rpath,"$LIBTORCH/lib" \
  -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -o "$results/depthwise-reference"
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for batch in 1 16; do
  "$results/depthwise-reference" "$batch" || exit
  "$runner" benchmarks/conv2d/depthwise_profile.lua "$batch" auto || exit
  "$runner" benchmarks/conv2d/depthwise_profile.lua "$batch" scope || exit
done
```

The original CUDA full sum assigned the entire image loss to one thread.
On separate A10G runs of the same recipe, adding the parallel full sum
reduced the batch-1 median step from 149.40 to 4.70 ms with automatic GC.
The reduction uses float64 partials. CUDA tests cover a large contiguous
view with an offset, both output shapes, backward, and opposite infinities.

| Batch | Engine and allocation policy | p50 ms | p95 ms | Peak allocated MiB |
| ---: | --- | ---: | ---: | ---: |
| 1 | LibTorch with cuDNN | 0.50 | 0.51 | 5.38 |
| 1 | Snowmoon automatic GC | 4.70 | 7.25 | 1,012.79 |
| 1 | Snowmoon per-update memory scope | 1.86 | 3.56 | 66.14 |
| 16 | LibTorch with cuDNN | 1.00 | 1.02 | 85.79 |
| 16 | Snowmoon automatic GC | 9.68 | 15.84 | 14,282.72 |
| 16 | Snowmoon per-update memory scope | 5.78 | 6.13 | 980.14 |

The largest allocation at batch 16 was 112 MiB, and automatic GC acquired
1,003 blocks over the run versus 64 with a per-update scope. At batch 16,
peak reserved memory was 14,282.80 MiB with automatic GC and 980.14 MiB
with the scope. Both engine pairs started and finished within `6e-8` in
loss. The timings include the cost of cleanup when a scope is enabled.

### Direct CUDA depthwise convolution

The direct path covers contiguous float32 channels-last tensors with
`3×3` kernels, stride 1, padding 1, and a depthwise multiplier of 1. It
reads pixels directly for forward and input gradients. Weight gradients
reduce fixed tiles into float64 partials before reducing across tiles.
Use `depthwise-direct` in place of `depthwise` for the MNIST reference and
restart check to select multiplier 1. The focused CUDA convolution test
also compares forward and both gradients with the grouped implementation.

Compare both paths with the same per-update memory scope.

```sh
for batch in 1 16; do
  "$results/depthwise-reference" "$batch" || exit
  for path in grouped direct direct grouped; do
    "$runner" benchmarks/conv2d/depthwise_profile.lua "$batch" scope full "$path" || exit
  done
  "$results/depthwise-reference" "$batch" || exit
done
```

On the A10G, the direct path matched the grouped output and both gradients
within `2e-6` in the focused test. In the multiplier-1 MNIST model it
matched the LibTorch CPU loss exactly, with maximum differences of
`5.59e-9` for input gradients and `7.46e-8` for parameter gradients.
The fresh-process replay matched the remaining losses and final checkpoint
bytes. Both Snowmoon paths produced the same reported initial and final
losses in the timing runs.

| Batch | Grouped p50 | Direct p50 | LibTorch p50 | Grouped peak | Direct peak | LibTorch peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.91 ms | 1.39 ms | 0.51 ms | 66 MiB | 28 MiB | 5 MiB |
| 16 | 5.77 ms | 1.80 ms | 1.00 ms | 980 MiB | 393 MiB | 86 MiB |

Latency values are means of two trial medians. Memory is peak allocated
memory from each engine. At batch 16, the direct path used 60% less peak
memory and cut latency by 69% relative to grouped convolution. Its largest
allocation was 14 MiB, down from 112 MiB.

### Dense pointwise convolution and activation lifetime

For dense `1×1` convolution with stride 1, no padding, and contiguous
float32 input, the matmul reads a view of the existing input. The A10G
comparison kept direct depthwise convolution enabled throughout and ran
the old and new pointwise implementations in before/after/after/before
order, using the same recipe and per-update scope as above.

| Batch | Before p50 | Input view p50 | LibTorch p50 | Before peak | Input view peak | LibTorch peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.42 ms | 1.31 ms | 0.51 ms | 28.2 MiB | 24.2 MiB | 5.4 MiB |
| 16 | 1.86 ms | 1.57 ms | 1.00 ms | 393.1 MiB | 337.1 MiB | 85.8 MiB |

Snowmoon latency is the mean of two trial medians. Peak is allocator-reported
allocated memory. The focused CUDA convolution tests and MNIST CNN
comparison passed, and a fresh process reproduced the remaining losses
and final checkpoint bytes. The two pointwise paths reported identical
initial and final losses in the timing runs.

Run the separate phase diagnostic with both tape lifetimes.

```sh
for mode in phases single-use-phases; do
  "$runner" benchmarks/conv2d/depthwise_profile.lua 16 scope "$mode" direct || exit
done
```

With the loss still referenced after backward, live memory after explicit
GC was 98 MiB with the regular tape and 28 MiB with the internal single-use
tape. Releasing the loss brought both to 28 MiB. Reserved memory stayed at
267 MiB in both diagnostics. These snapshots include synchronization and
GC at each phase and measure activation lifetime independently of step
latency.

A separate A10G comparison used the public `backward()` API and automatic
GC at batch 16. Each variant ran twice with 12 warmup and 30 timed updates
per trial. The loop either held the previous loss through the next update
or dropped it at the end of its iteration. Both variants reported identical
losses. Across all trials, median update times were 2.53–2.73 ms and peak
allocated memory was 5.35–5.44 GiB. Releasing the tape did not lower the
observed peak under automatic GC in this run. Tape release removes Lua
references to saved tensors. The allocator can reuse the storage after
their finalizers run.
