# SmolLM checkpoint verification

The harness loads the published SmolLM2-135M checkpoint and compares Snowmoon against an independent LibTorch C++ implementation. It uses two fixed six-token sequences. The trace records the embedding, rotated queries, attention output, gated MLP activation, and residual at each block, followed by final normalized activations, every logit, and cross-entropy loss.

The FP32 training trace includes every value of the tied embedding gradient, both gradient contributions for selected rows, and 257 evenly spaced values per parameter for gradients, both AdamW moments, and update deltas. The complete selected rows of the tied moments and update are also checked. The harness verifies that the optimizer registers the shared parameter once and writes it once. The report includes aggregate and worst-record errors.

## Named checkpoint loading

The FP32 model opens the checkpoint with `sm.checkpoint.with_tensors`, widens
each requested weight on the host, moves it to the requested device, and
passes the result to `Embedding`, `Linear`, or `RMSNorm`. The embedding
and output projection register the same tensor object. The BF16 modes retain
the benchmark's explicit arithmetic and rounding rules.

On one A10G, separate fresh processes loaded the full 134,515,008-parameter
model with the previous eager reader and the named reader. These figures
stop at model construction. Host RSS comes from `getrusage` and CUDA memory
comes from Snowmoon's allocator.

| Full FP32 model load | Previous eager reader | Named reader |
| --- | --- | --- |
| Time | `4.30 s` | `3.81 s` |
| Peak host RSS | `1,187.73 MiB` | `1,065.82 MiB` |
| Peak CUDA allocated | `624.77 MiB` | `547.24 MiB` |
| Peak CUDA reserved | `680.78 MiB` | `547.24 MiB` |

With named loading, the A10G FP32 update passed against a fresh Linux
LibTorch reference. Relative L2 error was `1.32e-6` for logits and `3.35e-6`
across all 28,311,552 shared gradient values. The range of CUDA memory above
measures loading. The training run allocates gradients, saved activations,
and AdamW state after loading.

## Prepare the reference

Run from the Snowmoon checkout with LibTorch and `nlohmann/json.hpp` installed. The trace stores little-endian FP32 values. The published BF16 weights are widened exactly for the FP32 and FP64 runs. [Pinned checkpoint and configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/28e66ca6931668447a3bac213f23d990ad3b0e2b)

```sh
out=build/release-checks/smollm2-135m
mkdir -p "$out"
revision=28e66ca6931668447a3bac213f23d990ad3b0e2b
curl -fL "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$revision/model.safetensors" \
    -o "$out/model.safetensors"
printf '%s  %s\n' 80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1 \
    "$out/model.safetensors" | shasum -a 256 -c

LIBTORCH=/path/to/libtorch
JSON_INCLUDE=/path/to/include
c++ -std=c++17 -O2 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
    -I"$JSON_INCLUDE" benchmarks/smollm2/reference.cpp -L"$LIBTORCH/lib" \
    -Wl,-rpath,"$LIBTORCH/lib" -ltorch -ltorch_cpu -lc10 -o "$out/reference"

for mode in fp32 fp64 bf16 bf16-train; do
    "$out/reference" "$out/model.safetensors" benchmarks/smollm2/tokens.txt "$out/$mode.trace" "$mode"
done
```

## Weight-only inference

`verify_quantized.lua` compares 210 packed transformer projections with the
same FP32 checkpoint. It evaluates 12 fixed token positions and keeps the
tied embedding and output head in FP32. The byte counts include projection
scales and row padding.

```sh
OPENBLAS_NUM_THREADS=1 snowmoon run benchmarks/smollm2/verify_quantized.lua \
    "$out/model.safetensors" benchmarks/smollm2/tokens.txt cpu
OPENBLAS_NUM_THREADS=1 snowmoon run benchmarks/smollm2/verify_quantized.lua \
    "$out/model.safetensors" benchmarks/smollm2/tokens.txt cpu 32
```

| Projection format | Projection weights | Cross-entropy | Relative logit error | Top-token agreement |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 405.00 MiB | 12.184783 | 0% | 12/12 |
| INT8, per row | 101.84 MiB | 12.233195 | 4.66% | 11/12 |
| INT4, groups of 64 | 56.95 MiB | 12.190784 | 20.22% | 4/12 |
| INT4, groups of 32 | 63.28 MiB | 12.522536 | 24.48% | 6/12 |

Top-token agreement and logit error expose differences that aggregate
cross-entropy hides on this fixture. Use a larger evaluation set when choosing
which projections to quantize for deployment.

## CUDA Graph replay

`benchmark_cuda_graph.lua` takes the checkpoint used above and measures the
first block's gate, up, and down INT8 projections with SiLU, gating, and the
residual add. Each trial alternates two batch-one inputs and writes into the
same output buffer. The harness compares graph outputs with eager results
before timing. It measures completed work, including input staging and the
output copy, over five sets of 256 updates.

```sh
snowmoon run benchmarks/smollm2/benchmark_cuda_graph.lua "$out/model.safetensors"
```

| GPU | Eager median | JIT median | Graph median | Warm graph setup |
| --- | ---: | ---: | ---: | ---: |
| A10G | 88.27 µs | 104.20 µs | 28.78 µs | 1.07 ms |
| T4 | 131.81 µs | 164.35 µs | 80.40 µs | 1.35 ms |

Both GPUs captured six native kernel nodes. Capture retained 44 KiB of live
tensor buffers and reused memory already reserved by the allocator. These
timings cover one fixed-shape MLP block.

## Check Snowmoon

Set `SNOWMOON_OPENBLAS` to the path to OpenBLAS for the CPU checks. The FP32 trace supports a forward-only check or a full training-step check. The FP64 trace measures how close the Snowmoon FP32 forward pass is to the higher-precision reference.

```sh
snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/fp32.trace" cpu fp32-forward
snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/fp64.trace" cpu fp64
snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/bf16.trace" cpu bf16

export NVIDIA_TF32_OVERRIDE=0
for mode in fp32 bf16; do
    snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
        benchmarks/smollm2/tokens.txt "$out/$mode.trace" cuda "$mode"
done
snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/bf16.trace" cuda bf16-isolated
snowmoon run benchmarks/smollm2/verify.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/bf16-train.trace" cuda bf16-train
```

The BF16 comparison uses a matched forward precision policy. Projections take BF16 operands, accumulate in FP32, and return BF16. RMSNorm rounds before multiplying by its learned weight, RoPE rounds after rotation, and attention scores, softmax, value accumulation, and loss use FP32. The C++ reference widens the rounded operands exactly for its matrix multiplies. Snowmoon uses BF16 CUDA matmul on a supported GPU. CPU verification widens the already-rounded projection operands to use FP32 OpenBLAS.

`bf16-isolated` compares each block with the reference using the same incoming residual. The regular `bf16` check feeds each block's result to the next block and tests the accumulated error. Both check the relative L2 error of the worst block output and the largest absolute difference relative to that output's peak magnitude. Final logits and loss have their own limits.

`bf16-train` casts the two operands of each linear projection to BF16 and returns FP32. All other activations, master weights, parameter gradients, and AdamW moments stay FP32. LibTorch rounds the projection operands to BF16, widens them exactly for FP32 math, and applies an FP32 straight-through gradient through the casts. The two training modes report live and peak Snowmoon allocator bytes at each phase. Each mode runs in a fresh process, so its peak starts at model load and includes the harness's observation buffers.

## Verified results

| Snowmoon run | LibTorch reference | Logit relative L2 error |
| --- | --- | --- |
| CPU FP32 | FP32 | `2.10e-6` |
| CPU FP32 | FP64 | `1.56e-6` |
| A10 FP32 | FP32 | `2.15e-6` |
| CPU BF16 | Matched BF16 policy | `0.704%` |
| A10G BF16 | Matched BF16 policy | `1.00%` |
| A10G BF16 with reference residuals | Matched BF16 policy | `0.00644%` |

The A10 FP32 loss went from `12.184781` to `11.085762` after one AdamW update. The full shared gradient had `2.86e-5` relative L2 error against LibTorch, and the locally reconstructed lookup and projection gradients summed to the shared gradient within `9.54e-7` maximum absolute error on the selected rows.

The initial BF16 run exceeded a fixed absolute tolerance of `3` for intermediate activations. These activations span different scales, so the harness now gates the worst per-record relative L2 and peak-scaled errors and reports the raw absolute error. On the A10G rerun, the worst per-record relative L2 error was `3.50%` end to end and `0.199%` with reference residuals. Both end-to-end BF16 runs agreed with LibTorch on all 12 highest-logit token IDs.

## A10G training result

| Snowmoon mode | Loss before and after AdamW | Logit relative L2 | Shared gradient relative L2 | Sampled AdamW delta relative L2 | Peak allocated | Peak reserved |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | `12.184781 → 11.085762` | `2.15e-6` | `2.86e-5` | `0.0744%` | `2.797 GiB` | `3.332 GiB` |
| BF16 projection operands | `12.198209 → 12.063117` | `0.508%` | `0.833%` | `7.45%` | `3.627 GiB` | `3.627 GiB` |

The BF16 projection run matched all 12 highest-logit IDs and the tied parameter was updated once. It exceeded the training comparison limits for the gradients, moments, and update deltas. The matched LibTorch loss was `12.172684 → 12.055946`. Peak allocated memory increased by `29.7%` for this workload. An earlier policy that also stored intermediate outputs in BF16 reached `1.96%` relative L2 on the shared gradient and `15.0%` on the sampled AdamW deltas. Both policies kept FP32 master weights and optimizer state.

A CPU forward diagnostic for the projection-only policy measured `0.428%` logit relative L2 end to end. Feeding each block the LibTorch residual reduced the worst block error from `1.04%` to `0.0122%` and produced identical logits when the head received the reference residual. The diagnostic used the unchanged checkpoint weights, whose BF16 values widen exactly to FP32. This isolates the effect of accumulated forward differences on CPU. Backward still needs a matched-input comparison.

## Incremental decoding

Compare all cached logits with the full-sequence result on the published model.
The probe prefills four tokens, decodes one token, then appends multi-token
chunks. It resets the same buffers and repeats with a different prompt.

```sh
snowmoon run benchmarks/smollm2/verify_cache.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt cpu
snowmoon run benchmarks/smollm2/verify_sampling.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt cpu
```

The sampling probe uses temperature, top-k, and top-p together to compare
eight seeded draws from cached decoding and full-prefix recomputation.

## ONNX export

Export the fixed six-token FP32 forward pass and compare every logit with
ONNX Runtime. Set `ONNX_RUNTIME` to the absolute path of an extracted ONNX
Runtime C++ SDK for your platform.

```sh
mkdir -p "$out/onnx"
snowmoon run benchmarks/smollm2/verify_onnx.lua "$out/model.safetensors" \
    benchmarks/smollm2/tokens.txt "$out/onnx"
c++ -std=c++17 -O2 -I"$ONNX_RUNTIME/include" tests/jit/onnx_runtime.cpp \
    -L"$ONNX_RUNTIME/lib" -Wl,-rpath,"$ONNX_RUNTIME/lib" -lonnxruntime -o "$out/verify-onnx"
"$out/verify-onnx" "$out/onnx" 0.003
```

## Inference benchmarks

Use the [CUDA inference benchmark suite](../inference/README.md) for
last-token prefill, long-context decoding, and cross-runtime timing.
The [SmolLM prefill baseline](../inference/records/#earlier-smollm-prefill-checks)
summarizes the L40S results and identifies the archive with the H100 runs.
