# Six-layer Shakespeare-char benchmark

The benchmark uses six layers, width 384, six heads, 256-character contexts, float32 and an effective batch of 64. The matched run exports Snowmoon's initialized weights and sampled batches for LibTorch 2.10.0 and disables dropout and TF32. The Snowmoon sweep and profile use the training recipe's 20% dropout. Changing the microbatch size changes the assigned dropout masks, so compare losses before and after a change at the same microbatch size. Throughput counts training tokens and excludes validation and checkpoint writes. The allocator peaks cover training and validation in the same process. LibTorch reads its fixture during the timed loop, while Snowmoon samples from its loaded corpus.

## Success criteria

| Check | Pass condition |
| --- | --- |
| Resume | On each tested device, a fresh process replays the exact next batches and loss trace. The final checkpoint is byte-identical, including parameters and both AdamW moment sets. |
| Gradient accumulation | With dropout disabled, splitting the same batch leaves loss and gradients within `2e-6`, gradient norm within `2e-5`, parameters and first moments within `2e-7`, and second moments within `1e-8` absolute error. |
| Matched learning | Initial validation, each of four training losses, and final validation agree with LibTorch within `2e-4` nats. |
| Batch sweep | Record tokens/sec, validation loss and wall time, and peak allocated and reserved bytes for microbatches 4, 8, and 16. Estimate the 5,000-update budget using the measured training and validation rates. |
| GPU change | Profile the full recipe first. Keep one change only if CPU and CUDA checks pass, validation stays within `2e-4` nats of baseline, peak reservation grows by at most 5%, and matched runs show at least 10% higher throughput or 20% lower GPU time in the targeted kernel family with no more than a 3% throughput regression. |
| Full recipe | Validate a restart during the 5,000-update run and report held-out loss with the configured 200 batches. The learning target is about 1.47 nats. |

## Commands

Run from the repository root. The checkpoint test is included in `make test` and `make test-cuda`.

```sh
make luajit
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
sh tests/training/shakespeare_char.sh "$runner" cpu
```

The Modal launcher uses the JavaScript SDK already installed in `build/modal/node_modules`, a local `build/tiny-shakespeare.txt`, and a prepared parent image with pinned LuaJIT, LibTorch CUDA 12.6, and Nsight Systems. `prepare` builds on CPU. The benchmark uses an A10G by default and terminates its sandbox after the command completes.

```sh
npm install --no-save --prefix build/modal modal@0.12.0
sh examples/tiny_gpt/fetch_shakespeare.sh build/tiny-shakespeare.txt
node benchmarks/shakespeare_char/modal.cjs prepare "$PARENT_IMAGE"
node benchmarks/shakespeare_char/modal.cjs baseline "$PARENT_IMAGE"
node benchmarks/shakespeare_char/modal.cjs matched "$BENCHMARK_IMAGE"
node benchmarks/shakespeare_char/modal.cjs compare "$PARENT_IMAGE" \
  build/release-checks/shakespeare-char-baseline-source.tar.gz
SNOWMOON_MODAL_GPU=T4 node benchmarks/shakespeare_char/modal.cjs verify "$PARENT_IMAGE"
node benchmarks/shakespeare_char/modal.cjs pilot "$PARENT_IMAGE" 8
```

The baseline stores the source used and an Nsight report with SQLite export under `build/release-checks/`. Run `baseline` on the version you want to compare against before applying a candidate. The comparison alternates baseline and candidate runs in one sandbox and replays a full-size checkpoint in a fresh process. The pilot uses 32 updates and the full validation batch count to estimate the training budget. For the profile, the second update is captured after initialization and the first optimizer step. Use the kernel timeline and inspect how neighboring lanes address memory before picking a kernel change. [The Ultra-Scale Playbook on memory coalescing](https://nanotron-ultrascale-playbook.static.hf.space/index.html#memory_coalescing)

```sh
tar -xzf build/release-checks/shakespeare-char-baseline-profile.tar.gz -C build/release-checks
sqlite3 build/release-checks/profile.sqlite < benchmarks/shakespeare_char/profile.sql
```

## Matched update with tensor comparisons

The step check runs one update at context 256 with six layers, width 384,
eight microbatches of eight sequences, and FP32 math on both engines. Dropout
and TF32 are disabled. Snowmoon verifies every initial parameter and training
token against the fixture used by LibTorch. The comparison checks the eight
sets of logits, loss and gradient norm, clipped gradients, parameter deltas,
and both AdamW moments for each of the 39 parameter tensors. It also compares
validation loss before and after the update.

Prepare the LibTorch image with the current reference source, then use the
returned image ID for the two short checks.

```sh
node benchmarks/shakespeare_char/modal.cjs prepare "$PARENT_IMAGE"
SNOWMOON_MODAL_GPU=A10G node benchmarks/shakespeare_char/modal.cjs matched-step "$BENCHMARK_IMAGE"
SNOWMOON_MODAL_GPU=T4 node benchmarks/shakespeare_char/modal.cjs matched-step "$BENCHMARK_IMAGE"
```

| Measurement | A10G | T4 |
| --- | ---: | ---: |
| Training loss absolute difference | `1.16e-9` | `1.21e-7` |
| Final validation loss absolute difference | `1.21e-7` | `1.81e-7` |
| Logit maximum absolute difference | `1.61e-6` | `1.73e-6` |
| Clipped gradient maximum absolute difference | `5.59e-9` | `5.59e-9` |
| Parameter delta maximum absolute difference | `4.74e-8` | `4.14e-8` |
| First moment maximum absolute difference | `5.82e-10` | `5.82e-10` |
| Second moment maximum absolute difference | `2.05e-12` | `2.73e-12` |

Both runs passed using LibTorch 2.10.0 and image `im-4RwAHHUAGLFt4kEzMIKnmq`.
Logs for the two GPUs are `shakespeare-char-matched-step-a10g.log` and
`shakespeare-char-matched-step-t4.log` under `build/release-checks/`. Tensor
snapshots copy data to the host, so use the throughput benchmark for timing.

### Fourth update with dropout

Pass `warmed` after the image ID to include a second trial with 20% dropout.
Both engines use the same per-microbatch dropout seeds and train for three
updates before capturing update four. AdamW uses moments accumulated during
those earlier updates. The comparator checks the batch, loss, gradient norm,
and learning rate at every update. At update four it also checks the starting
weights, logits, gradients, parameter deltas, and both AdamW moments. Each
delta is computed from its own engine's weights immediately before the update.

```sh
SNOWMOON_MODAL_GPU=A10G node benchmarks/shakespeare_char/modal.cjs matched-step "$BENCHMARK_IMAGE" warmed
SNOWMOON_MODAL_GPU=T4 node benchmarks/shakespeare_char/modal.cjs matched-step "$BENCHMARK_IMAGE" warmed
```

| Maximum absolute difference | A10G | T4 |
| --- | ---: | ---: |
| Training loss across all four updates | `1.77e-7` | `2.10e-7` |
| Final validation loss | `3.30e-8` | `3.03e-9` |
| Update-four logits | `1.91e-6` | `1.67e-6` |
| Update-four clipped gradients | `9.31e-9` | `7.45e-9` |
| Update-four parameter deltas | `7.45e-9` | `5.96e-8` |
| Update-four first moments | `1.40e-9` | `1.16e-9` |
| Update-four second moments | `5.46e-12` | `5.46e-12` |

Both GPUs passed the initial and fourth updates using image `im-hW8Ax3ZwhCUkMbBDFRdt2N`.
Logs are `shakespeare-char-warmed-step-a10g.log` and `shakespeare-char-warmed-step-t4.log`
under `build/release-checks/`.

## A10G results

The parent image used for these runs was `im-8az07pNXeUH67b5dQgGeG5`. The compiled LibTorch comparison image was `im-EjxFnx5H7LfK3FBnyHQeHV`. Both use CUDA 12.6.

The matched float32 experiment passed with a maximum absolute loss difference of `1.5e-7` nats. Final validation loss was `3.46915910` in Snowmoon and `3.46915911` in LibTorch. After the memory change, Snowmoon reached 38,031 tokens/sec against LibTorch's 80,513, with peak allocator reservation of 4.92 GiB and 0.59 GiB respectively. LibTorch's final two-batch validation took about 0.11 seconds.

The trace of one microbatch-8 update had 8,779 kernel launches, 401 ms of summed kernel time, and 2.15 s of elapsed GPU timeline. It recorded 6,731 `cudaMalloc` calls and 6,743 `cudaFree` calls. Contiguous reductions accounted for 38 ms of kernel time. The experiment returned temporary tensors to the CUDA caching allocator at each microbatch boundary. In the follow-up trace, allocation calls dropped to 132, frees dropped to zero, and the GPU timeline fell to 430 ms. The kernel count stayed at 8,779. In the two alternating pairs, mean throughput rose from 7,769 to 37,823 tokens/sec (4.87×). Final validation loss was `3.41566958` in all four runs.

| Microbatch | Baseline tokens/sec | Baseline peak allocated / reserved | Baseline validation time | Collected tokens/sec | Collected peak allocated / reserved | Collected validation time | Final validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8,794 | 21.81 / 21.81 GiB | 1.409 s | 34,593 | 2.87 / 2.87 GiB | 0.356 s | 3.51114222 |
| 8 | 7,999 | 21.81 / 21.81 GiB | 1.221 s | 37,404 | 5.21 / 5.21 GiB | 0.309 s | 3.51014338 |
| 16 | 10,815 | 21.81 / 21.81 GiB | 0.946 s | 39,148 | 9.89 / 9.89 GiB | 0.283 s | 3.51117599 |

Each row uses four updates, and validation time is for the two-batch pass after update four. The loss was identical before and after the change at the printed precision. Microbatch 8 used 53% of the peak memory of microbatch 16, with about 4.5% lower training throughput in this sweep.

The CPU suite and T4 CUDA suite passed. On the A10G, the full-size model stopped after update one, resumed in a fresh process, matched update-two losses, and produced a byte-identical final checkpoint.

The 32-update A10G pilot used microbatch 8 and the full 200-batch validation passes. Validation loss fell from `4.30730017` to `2.56359012`. The run measured 38,012 tokens/sec and 5.21 GiB peak reservation. The initial and final validation passes took 31.396 s and 30.251 s.

At those rates, 5,000 updates project to about 36 minutes of training and 11 minutes of validation. The estimate excludes sandbox startup and checkpoint writes. At Modal's published A10 rate, 47 minutes is about US$0.85 in GPU charges, plus CPU, memory, and any storage. The 1.47-nat target remains a full-run acceptance criterion. [Modal pricing](https://modal.com/pricing)

## Full run with persistent checkpoints

Use a fresh run name for the 250-update rehearsal. The launcher saves the source and corpus snapshot, checkpoint, and validation log to the `snowmoon-shakespeare-checkpoints` Modal Volume. `finish` starts a fresh sandbox, verifies the restored checkpoint against the recorded validation loss, and resumes at update 251. It saves the latest checkpoint and validates every 250 updates. If training is interrupted, invoke `finish` again with the same run name to start from that latest checkpoint. Use one launcher per run name. [Modal Volume persistence](https://modal.com/docs/guide/volumes)

```sh
export MODAL_PROFILE=default
node benchmarks/shakespeare_char/train_modal.cjs rehearse "$PARENT_IMAGE" shakespeare-release
node benchmarks/shakespeare_char/train_modal.cjs finish "$PARENT_IMAGE" shakespeare-release
```

Both phases use one A10G with microbatch 8 and 200 validation batches. Each invocation terminates its sandbox on completion or interruption. A first attempt at each phase has a combined 60-minute sandbox lifetime cap. The Volume keeps `rehearsal.chk`, `latest.chk`, the logs, and `completed.txt` with the final validation result.

New runs also keep `best.chk`. Its validation loss and batch count are stored inside the same atomic checkpoint as the weights and optimizer state. A resumed process replaces it only when validation improves on the same recipe and batch count. The latest resume checkpoint follows the regular save interval.

### 5,000-update result

Run `a10g-20261212` resumed at update 251 after reproducing the update-250 validation loss of `2.06658391` to eight decimal places in a fresh sandbox. Training processed 81,920,000 tokens at about 43,411 tokens/sec, with 5.21 GiB peak reservation across the two phases. The best measured holdout loss was `1.46584082` at update 1,750. The final checkpoint finished above the 1.47-nat target, at `1.68353983`. Training loss fell from `1.19400965` to `0.80038831` over the same interval.

| Update | Validation loss (nats) |
| ---: | ---: |
| 0 | 4.30730017 |
| 250 | 2.06658391 |
| 1,000 | 1.51744387 |
| 1,750 | 1.46584082 |
| 2,500 | 1.48982994 |
| 4,000 | 1.62986207 |
| 5,000 | 1.68353983 |

The checkpoint Volume keeps update 250 and the final update. The earlier best loss is recorded in `training.log`.

To verify the final checkpoint independently, rebuild the LibTorch benchmark image and pass the completed run name. The command evaluates the final Snowmoon weights in LibTorch on all 200 validation batches, then compares a separate 250-update run with the same initial parameters, batches, dropout masks, and learning-rate schedule. The longer comparison uses eight validation batches and tolerates `0.02` nats per training update and `0.01` at final validation. The final-checkpoint evaluation tolerance is `2e-4` nats.

```sh
node benchmarks/shakespeare_char/modal.cjs prepare "$PARENT_IMAGE"
node benchmarks/shakespeare_char/modal.cjs matched-long "$BENCHMARK_IMAGE" shakespeare-release
```

LibTorch scored the completed weights at `1.68353981` nats, within `2e-8` of Snowmoon over all 200 validation batches. In the separate 250-update check, the largest training loss difference was `0.01006195` nats at update 209. Final validation differed by `0.00771138` nats (`2.06753121` in LibTorch and `2.05981983` in Snowmoon). Both checks passed. The falling training loss and rising held-out loss after update 1,750 are consistent with overfitting on this recipe and seed.

## Attribute training time to operations

Run `profile-ops` on the eager version to save an annotated trace and the matching source archive. It marks the CUDA launches submitted by GELU, LayerNorm, attention, and feed-forward linear layers in forward and backward. Backward kernels launched outside their gradient rules, including generic accumulation, appear under `sm.backward.other`. The SQL report attributes GPU duration by launch correlation. [Nsight Systems analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

```sh
node benchmarks/shakespeare_char/modal.cjs profile-ops "$PARENT_IMAGE"
mkdir -p build/release-checks/profile-ops
tar -xzf build/release-checks/shakespeare-char-profile-ops-profile.tar.gz -C build/release-checks/profile-ops
sqlite3 build/release-checks/profile-ops/profile.sqlite < benchmarks/shakespeare_char/operations.sql
node benchmarks/shakespeare_char/modal.cjs compare-gelu "$PARENT_IMAGE" \
  build/release-checks/shakespeare-char-profile-ops-source.tar.gz
```

The GELU comparison alternates two eager runs and two fused runs on the same A10G. Each runs 32 updates, with microbatch 8, effective batch 64, and the recipe's dropout enabled. The acceptance gates are CPU and CUDA output and gradient parity, held-out loss within `2e-4` nats of the eager run, and at least 10% more throughput.

### Exact GELU result

The eager trace attributed 86.122 ms of 366.524 ms of GPU kernel time to exact GELU. Attention spent much of its time in cuBLAS. GELU's 672 launches all used the matrix pointwise kernel, which made the erf-based activation the first fusion candidate.

| Measurement | Eager composition | Fused CUDA |
| --- | ---: | ---: |
| Mean training tokens/sec, two runs | 38,505 | 48,969 |
| Peak reserved memory | 5.21 GiB | 3.99 GiB |
| GELU forward GPU time per traced update | 46.571 ms | 2.506 ms |
| GELU backward GPU time per traced update | 39.551 ms | 3.687 ms |
| GELU GPU launches per traced update | 672 | 96 |
| Held-out loss after 32 updates | 2.56769203 | 2.56769203 |

Throughput rose 27.2%. The largest loss difference in either matched pair was `3e-8` nats. CPU tests, CPU fuzzing, the T4 CUDA suite, and a local LuaRocks install passed. The checkpoint regression test preserved an earlier best through a fresh process, retained it after a worse validation, and replaced it after an improvement.

### Wide LayerNorm result

After GELU fusion, LayerNorm accounted for 48.987 ms across 2,496 attributed launches per traced update. Width 384 used the composition. The new path assigns a warp to each contiguous float32 row from 129 through 512 columns. Neighboring lanes read neighboring columns, and each reduction accumulates in double before returning float32. The existing narrow kernel and composition cover the other cases. [CUDA warp shuffle behavior](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

| Measurement | Post-GELU baseline | Wide LayerNorm |
| --- | ---: | ---: |
| Mean training tokens/sec, two runs | 48,134 | 56,074 |
| Peak reserved memory | 3.99 GiB | 3.43 GiB |
| LayerNorm forward GPU time per traced update | 19.821 ms | 4.861 ms |
| LayerNorm backward GPU time per traced update | 29.166 ms | 7.668 ms |
| LayerNorm attributed launches | 2,496 | 520 |
| Total GPU launches | 8,155 | 5,659 |
| Held-out loss after 32 updates | 2.56769203 | 2.56769203 |

Throughput rose 16.5%, and the largest loss difference in either matched pair was `3e-8` nats. CPU tests and fuzzing passed. The T4 suite passed parity for the output and input, gain, and bias gradients, including rows of width 384 with large input offsets and the fallback at width 513.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-ops "$PARENT_IMAGE" \
  build/release-checks/shakespeare-char-layer-norm-before-source.tar.gz
node benchmarks/shakespeare_char/modal.cjs profile-ops "$PARENT_IMAGE" layer-norm
```

### Scaled causal softmax result

The post-LayerNorm trace attributed 152.238 ms of GPU time to attention, including cuBLAS calls. The candidate folds the score scale and causal mask into the existing wide-row softmax and its backward kernel. It applies to contiguous square float32 score tensors with 129–256 positions. The same attention layer uses its existing composition on other layouts, the CPU, and during JIT capture.

| Measurement | Post-LayerNorm baseline | Fused causal softmax |
| --- | ---: | ---: |
| Mean training tokens/sec, two runs | 56,808 | 63,524 |
| Peak reserved memory | 3.43 GiB | 2.96 GiB |
| Attention forward GPU time per traced update | 49.843 ms | 38.039 ms |
| Attention backward GPU time per traced update | 102.395 ms | 83.537 ms |
| Total GPU launches per traced update | 5,659 | 5,419 |
| Held-out loss after 32 updates | 2.56769203 | 2.56769203 |

Throughput rose 11.8%. All printed training and validation losses matched in both pairs. The T4 suite checked strided upstream gradients, an input view with a storage offset, and a masked future score containing NaN. CPU tests, 768 fuzz cases, and the local LuaRocks install passed.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-ops "$PARENT_IMAGE" \
  build/release-checks/shakespeare-char-causal-softmax-before-source.tar.gz
```

### Tiled column sums

Broadcast-gradient reductions accounted for 21.225 ms across 104 launches in the post-attention trace. Each 2,048 × 384 matrix used three blocks, and each thread walked all 2,048 rows. The new path splits contiguous column sums over 128-row tiles, giving that shape 192 blocks in the first pass. Neighboring lanes still read adjacent columns, and double-precision partial sums are combined before the result is rounded to float32.

| Measurement | Post-attention baseline | Tiled column sum |
| --- | ---: | ---: |
| Mean training tokens/sec, two runs | 63,703 | 67,243 |
| GPU time for the 104 broadcast column sums | 21.225 ms | 1.608 ms |
| Peak reserved memory | 3.177 GB | 3.178 GB |
| Held-out loss after 32 updates | 2.56769203 | 2.56769203 |

The targeted reductions used 92.4% less GPU time, and end-to-end training throughput rose 5.6%. This meets the kernel-time acceptance gate. All logged losses matched at the recorded precision. CPU tests and 768 fuzz cases passed. The T4 suite covered an offset input, partial row and column tiles, empty shapes, broadcast gradients, and opposite infinities.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-ops "$PARENT_IMAGE" \
  build/release-checks/shakespeare-char-column-sum-before-source.tar.gz
```

### BF16 matmul pilot

Set `SNOWMOON_CHAR_MATMUL=bfloat16` for opt-in BF16 matrix computation during training on CUDA compute capability 8.0 or newer. The runner uses cuBLAS's BF16 compute mode with FP32 input and output storage in eligible forward and backward matmuls. Validation, gradients, weights, and optimizer moments use FP32 storage. The checkpoint records the choice so resumed updates use the same recipe. [CUDA 12.6 cuBLAS compute types](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html)

The paired A10G pilot runs 128 updates per trial, through the 100-update learning-rate warmup. It uses the same data, initialization, dropout, and FP32 validation for both modes. The pilot requires at least 10% higher throughput, a maximum training loss difference of `0.02` nats, a final validation difference of at most `0.01` nats, and exact BF16 checkpoint replay in the fresh-process regression test.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-bf16 "$PARENT_IMAGE"
```

| Measurement | FP32 compute | BF16 compute |
| --- | ---: | ---: |
| Mean training tokens/sec, two runs | 67,917 | 121,820 |
| GEMM GPU time per traced update | 152.470 ms | 47.596 ms |
| Peak Snowmoon allocator reservation | 2.96 GiB | 2.96 GiB |
| FP32 held-out loss after 128 updates | 2.42105691 | 2.42433281 |

Throughput rose 79.4%, and 2,880 of 2,904 GEMM launches in the BF16 trace used BF16 Tensor Core kernels. The largest per-update loss difference was `0.0149934` nats at update 85. Final held-out loss differed by `0.0032759` nats. Both limits passed, as did BF16 checkpoint replay, CUDA routing and fallback tests, the T4 suite, the CPU suite, 768 fuzz cases, and the local LuaRocks install. These measurements cover 128 training updates on one A10G.

### Matched convergence through update 1,750

The convergence runner trains FP32 first and BF16 second in the same A10G sandbox. Both trials use microbatch 8, effective batch 64, the recipe's 20% dropout, and the same 200-batch FP32 validation every 250 updates. The pilot passes if the final and best BF16 validation losses are each within `0.02` nats above the corresponding FP32 scores and BF16 training throughput is at least 10% higher.

```sh
node benchmarks/shakespeare_char/train_modal.cjs convergence "$PARENT_IMAGE" bf16-1750-release
```

The launcher uses a 20-minute sandbox cap and keeps one source snapshot and separate `float32/` and `bfloat16/` directories on the Modal Volume. Each trial retains `latest.chk`, `best.chk`, and its validation and training log. Invoking the same run name again resumes an incomplete trial from its latest saved update. The throughput gate uses complete training timing records for both trials.

Run `bf16-1750-20261212` passed both gates on the fixed recipe seed. Both trials achieved their best FP32 held-out loss at update 1,750. BF16 finished `0.00955968` nats lower and trained 1.7884× as fast. Timed training and validation took 568.175 seconds for FP32 and 373.966 seconds for BF16. Peak Snowmoon allocator reservation was 2.96 GiB in both trials.

| Update | FP32 training | BF16 training |
| ---: | ---: | ---: |
| 0 | 4.30730017 | 4.30730017 |
| 250 | 2.06670174 | 2.06949314 |
| 500 | 1.71977397 | 1.71528505 |
| 750 | 1.57372530 | 1.56604671 |
| 1,000 | 1.51498296 | 1.51596481 |
| 1,250 | 1.48367931 | 1.48025114 |
| 1,500 | 1.47636084 | 1.47079114 |
| 1,750 | 1.46644130 | 1.45688162 |

Scores use the same 200 validation batches in FP32. The BF16 training rate was 116,132 tokens/sec versus 64,937 for FP32. Both checkpoints and the source snapshot are stored under `snowmoon-shakespeare-checkpoints/bf16-1750-20261212`.

### Current LibTorch throughput comparison

The launcher measures two alternating 128-update pairs for FP32 and for BF16 on the same A10G. All runs use the same initial weights, token windows, 20% dropout masks, effective batch 64, microbatch 8, schedule, and FP32 validation batches. The reference uses one CUDA dropout kernel in each direction to reproduce the seeded masks. FP32 uses LibTorch's native matrix operations. For BF16, the reference calls the same cuBLAS compute type as Snowmoon and uses LibTorch autograd to run those matrix products with FP32 gradient storage. [cuBLAS compute types](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html) · [LibTorch custom autograd functions](https://docs.pytorch.org/cppdocs/api/autograd/custom_functions.html)

Throughput includes each engine's input staging and training loop. The reference reads tensor batches from a local fixture, and Snowmoon samples the same windows from its loaded corpus. The longer cross-engine check allows at most `0.03` nats per logged training loss and `0.01` nats for final validation. The archive contains every training log and a warmed BF16 trace for each engine.

```sh
node benchmarks/shakespeare_char/modal.cjs prepare "$PARENT_IMAGE"
node benchmarks/shakespeare_char/modal.cjs matched-throughput "$BENCHMARK_IMAGE"
mkdir -p build/release-checks/libtorch-throughput
tar -xzf build/release-checks/shakespeare-char-matched-throughput.tar.gz \
  -C build/release-checks/libtorch-throughput
```

| Precision | LibTorch tokens/sec | Snowmoon tokens/sec | LibTorch advantage | Final validation loss difference |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 86,722 | 66,333 | 30.7% | 0.00000328 nats |
| BF16 matmul | 131,507 | 116,823 | 12.6% | 0.00158904 nats |

The mean rates use two trials per engine and precision. The maximum per-update training loss differences were `6.53e-6` nats in FP32 and `0.00912381` nats in BF16. Both precision comparisons passed the learning gates. LibTorch and Snowmoon each launched 2,880 BF16 GEMMs during the captured update. Their BF16 traces measured 109.456 ms and 125.210 ms of summed GPU kernel time, and peak allocator reservation in the matched BF16 training trials was 0.71 GiB and 2.96 GiB respectively. Each allocator reports its own reserved memory.

Snowmoon made 33 device-to-host transfers in the traced BF16 update, compared with nine in LibTorch. The trace locates 16 Snowmoon reads after embedding kernels and eight after cross-entropy, accounting for all 24 additional transfers. These scalar status checks validate indices and targets. Snowmoon also made more allocations during the captured update, with 123 `cudaMalloc` calls versus nine in LibTorch. The trace reports CUDA API durations separately because blocking calls can include time spent waiting for GPU work.

```sh
for engine in libtorch snowmoon; do
  sqlite3 "build/release-checks/libtorch-throughput/$engine-bf16.sqlite" \
    < benchmarks/shakespeare_char/matched_profile.sql
done
```

### Host-validated indices

The Shakespeare batch loader validates token and target IDs while preparing the float32 upload buffer. The model uses the same check for its position IDs. CUDA indexed reads and cross-entropy skip the status transfer when the tensor's storage still has the validated version and the operation accepts its class range. A write through any alias invalidates the proof. Ordinary tensors and copies still use device validation.

The BF16 comparison repeats the same 128-update workload twice per engine. A third configuration constructs the same Snowmoon batches as ordinary tensors to exercise device validation on the same code and GPU. The archive includes a warmed update trace for each configuration.

| A10G configuration | Mean tokens/sec | Device-to-host reads per traced update | CUDA allocations per traced update | Final validation loss |
| --- | ---: | ---: | ---: | ---: |
| Snowmoon, device validation | 119,794 | 33 | 123 | 2.42160605 |
| Snowmoon, host validation | 120,440 | 9 | 120 | 2.42160605 |
| LibTorch | 133,735 | 9 | 9 | 2.42001701 |

Host validation eliminated all 16 embedding and eight cross-entropy status reads. Both Snowmoon runs produced identical logged losses at every update and validation point. All comparisons with LibTorch passed, with a maximum training loss difference of `0.00912381` nats and a final validation loss difference of `0.00158904` nats. Host validation improved mean throughput by 0.54% across these two trials, and LibTorch ran 11.0% faster. The trace measured 123.841 ms of summed kernel time for Snowmoon with host validation and 108.062 ms for LibTorch.

```sh
node benchmarks/shakespeare_char/modal.cjs matched-throughput "$BENCHMARK_IMAGE" index-checks
results=build/release-checks/shakespeare-char-index-checks
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-matched-throughput-index-checks.tar.gz -C "$results"
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
for trial in 1 2; do
  "$runner" benchmarks/shakespeare_char/compare_losses.lua \
    "$results/device-checks-bfloat16-$trial.log" "$results/snowmoon-bfloat16-$trial.log" 128 index-checks
  "$runner" benchmarks/shakespeare_char/compare_losses.lua \
    "$results/libtorch-bfloat16-$trial.log" "$results/snowmoon-bfloat16-$trial.log" 128 libtorch
done
for engine in libtorch device-checks snowmoon; do
  sqlite3 "$results/$engine-bf16.sqlite" < benchmarks/shakespeare_char/matched_profile.sql
done
```

### CUDA allocation warmup

All 120 driver allocations in the update-2 trace occurred in the first microbatch. The largest class was 4 MiB, with 48 allocations totaling 192 MiB. The candidate ran Lua collection immediately after clearing the previous update's gradients. This let Snowmoon reuse blocks from the previous update before it built the next graph.

| A10G BF16 measurement | Existing training loop | Collect after clearing gradients |
| --- | ---: | ---: |
| Driver allocations at update 2 | 120 | 30 |
| Driver allocations at update 32 | 0 | 0 |
| Peak reserved memory | 3,031 MiB | 2,898 MiB |
| Mean tokens/sec over two 128-update trials | 122,852 | 121,668 |
| Final validation loss | 2.42160605 | 2.42160605 |

All logged losses matched in both pairs. A full-size checkpoint after update 128 matched byte for byte, including parameters, both AdamW states, the data position, and dropout state. The collection cut peak reservation by 133 MiB and lowered measured throughput by 0.96%. The training loop keeps its existing collection schedule.

The update-32 baseline trace still spent 122.628 ms in GPU kernels. The generic strided pointwise kernel accounted for 11.095 ms across 96 launches. Each launch ran over 2,359,296 elements, the size of a packed query, key, and value projection for this microbatch.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-allocator "$BENCHMARK_IMAGE"
results=build/release-checks/shakespeare-char-allocator-comparison
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-allocator-comparison.tar.gz -C "$results"
for step in 2 32; do
  for variant in baseline candidate; do
    sqlite3 "$results/$variant-step-$step.sqlite" < benchmarks/shakespeare_char/matched_profile.sql
  done
done
```

### Flat CUDA indexing for contiguous gradients

Attention selects query, key, and value from one rank-five projection. During backpropagation, two additions merge the three contributions to its gradient. With six layers and eight microbatches, these additions account for all 96 generic pointwise launches in the warm trace. Each input to those additions is contiguous. The CUDA backend now uses one linear index for pointwise ops above rank four when the input strides allow it. Views with non-contiguous or broadcast strides still use the strided kernel.

| A10G BF16 measurement | Strided indexing | Flat indexing |
| --- | ---: | ---: |
| Time for 96 projection gradient additions at update 32 | 8.913 ms | 5.589 ms |
| Total GPU kernel time at update 32 | 118.554 ms | 115.298 ms |
| Mean tokens/sec over two 128-update trials | 128,390 | 131,577 |
| Final validation loss | 2.42278811 | 2.42278811 |

Both paired trials improved throughput, by 2.48% on average. The logged losses matched at every update, and the update-128 checkpoint matched byte for byte. Both configurations used the same cuBLAS kernels within the paired trace. The previous allocator experiment ran in a separate sandbox and selected a different cuBLAS kernel for 48 BF16 GEMMs per update. Compare throughput and numerical results within the paired run.

Archive `snowmoon/backend/cuda/kernels.lua` and `snowmoon/backend/cuda/elementwise.lua` from before the flat indexing change. The launcher loads those two files for the baseline and runs the current source for the candidate.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-pointwise "$BENCHMARK_IMAGE" "$POINTWISE_BASELINE_ARCHIVE"
results=build/release-checks/shakespeare-char-pointwise-comparison
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-pointwise-comparison.tar.gz -C "$results"
for variant in baseline candidate; do
  sqlite3 "$results/$variant-step-32.sqlite" < benchmarks/shakespeare_char/matched_profile.sql
done
```

### Flat indexing for contiguous matrices and rank-three and rank-four tensors

The same flat kernel now handles contiguous inputs starting at rank two. Dispatch checks the operation's broadcast strides, including for offset views and singleton dimensions. Strided broadcasts, transposes, and sliding windows keep their existing indexing. In the update-32 trace, 146 matrix launches and 192 rank-three or rank-four launches moved to the flat kernel. Summed time for the pointwise kernels fell from 23.769 ms to 23.113 ms.

| A10G BF16 configuration | Mean tokens/sec | Peak allocator reservation | Final validation loss |
| --- | ---: | ---: | ---: |
| Snowmoon, flat indexing above rank four | 126,519 | 2.96 GiB | 2.42160605 |
| Snowmoon, flat indexing from rank two | 127,921 | 2.96 GiB | 2.42160605 |
| LibTorch 2.10 | 133,364 | 0.71 GiB | 2.42001701 |

Both 128-update pairs improved, by 1.11% on average. Both Snowmoon variants recorded identical losses and produced byte-identical checkpoints. LibTorch was 4.25% faster than the candidate on the same device. Both cross-engine comparisons passed, with a maximum per-update loss difference of `0.00912381` nats and a final validation difference of `0.00158904` nats. Peak reservation uses each engine's allocator accounting.

Use the source archive from the version that routes only ranks above four to the flat kernel. The final argument labels the output archive so it can coexist with previous comparisons.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-pointwise "$BENCHMARK_IMAGE" "$POINTWISE_BASELINE_ARCHIVE" all-ranks
results=build/release-checks/shakespeare-char-pointwise-comparison-all-ranks
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-pointwise-comparison-all-ranks.tar.gz -C "$results"
for variant in baseline candidate; do
  sqlite3 "$results/$variant-step-32.sqlite" < benchmarks/shakespeare_char/matched_profile.sql
done
```

### Finer CUDA allocation sizes

The allocation log at update 2 recorded 1,616 requests for 3 MiB blocks and 480 requests for 12 MiB blocks. The original allocator rounded these requests to 4 and 16 MiB. The new allocator uses four size classes per doubling above 1 MiB, so both requests fit their own size class. Allocation reuse and cache trimming keep their existing behavior.

| A10G BF16 measurement | Powers of two | Finer size classes |
| --- | ---: | ---: |
| Peak allocated and reserved memory | 2.96 GiB | 2.15 GiB |
| Mean tokens/sec over two 128-update trials | 129,427 | 129,223 |
| Driver allocations at update 32 | 0 | 0 |
| Final validation loss | 2.42160605 | 2.42160605 |

Peak reservation fell by 832.5 MiB (27.5%). Mean throughput differed by 0.16%. The two pairs matched every logged loss, and the update-128 checkpoint matched byte for byte. In a separate allocation snapshot immediately after update 2, the candidate held 284.5 MiB in live blocks and 1,913.9 MiB in cached blocks. CPU tests, fuzzing, an isolated LuaRocks install, and the T4 CUDA suite passed.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-size-classes "$BENCHMARK_IMAGE" "$ALLOCATOR_BASELINE_ARCHIVE"
results=build/release-checks/shakespeare-char-size-classes-comparison
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-size-classes-comparison.tar.gz -C "$results"
```

The baseline archive contains the earlier `snowmoon/backend/cuda/allocator.lua`. The output contains both allocation snapshots, all training logs, and the warmed update traces.

### Intermediate gradient lifetime

The backward traversal now drops its reference to an intermediate gradient when it runs the rule that consumes it. Leaf gradients still reach the caller, and a reachable result still owns its graph for another backward call. The A10G comparison matched every logged loss and produced a byte-identical update-128 checkpoint.

| First microbatch of update 2 | Live allocator bytes, before and after |
| --- | ---: |
| End of forward | 1,118,390,784 |
| End of backward | 2,305,257,728 |
| After the microbatch collection | 199,336,960 |

Dropping references alone left the 2.15 GiB peak unchanged. The separately instrumented run showed the same live bytes at all three boundaries. Mean training rates were 131,938 and 132,345 tokens/sec across the two 128-update pairs. The CPU and T4 tests passed.

The Shakespeare CUDA recipe now requests one Lua collection at the midpoint
of the backward traversal in each microbatch. On the legacy default stream,
blocks returned to the pool can be used by later launches in the same pass.
The collection again at the microbatch boundary handles the remaining
temporary buffers.

| A10G BF16 measurement | Collection at microbatch exit | Additional collection during backward |
| --- | ---: | ---: |
| Peak reserved memory | 2.15 GiB | 1.58 GiB |
| Peak allocated memory | 2.15 GiB | 1.57 GiB |
| Mean training tokens/sec, two 128-update runs | 132,261 | 132,550 |
| Final validation loss | 2.42278811 | 2.42278811 |

The integrated recipe cut peak reservation by 578.4 MiB (26.3%), with a
0.22% difference in mean throughput. The traced update had zero driver
allocations in both variants. Losses matched across both pairs, and the
update-128 checkpoints matched byte for byte. The CPU suite, fuzz tests,
standalone LuaRock install, and T4 CUDA suite passed.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-gradient-collection "$BENCHMARK_IMAGE"
results=build/release-checks/shakespeare-char-gradient-collection-comparison
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-gradient-collection-comparison.tar.gz -C "$results"
```

The baseline disables the midpoint callback for the same recipe. The archive
includes both 128-update pairs, allocation snapshots at update 2, and warmed
Nsight traces at update 32.

### Microbatch sweep after the memory changes

The sweep runs microbatches 4, 8, and 16 on one A10G at an effective batch of
64, with BF16 matrix computation, 20% dropout, and 32 FP32 validation batches.
Each trial runs 128 updates. The second trial reverses the execution order.
Each size sees the same seeded token windows, and each repeat must match the
logged losses for its own size. The dropout masks depend on microbatch size,
so the validation values describe three runs with different dropout masks.

| Microbatch | Mean training tokens/sec | Peak allocated | Peak reserved | Final validation time | Final validation loss | Projected 5,000-update wall time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 97,137 | 0.94 GiB | 0.94 GiB | 2.500 s | 2.43410508 | 19.5 min |
| 8 | 132,501 | 1.57 GiB | 1.58 GiB | 2.068 s | 2.42682203 | 14.8 min |
| 16 | 135,465 | 2.84 GiB | 2.86 GiB | 1.858 s | 2.42537744 | 14.1 min |

Microbatch 16 trained 2.24% faster than 8 and reserved 81% more memory.
Microbatch 8 remains the setting for subsequent matched runs because it gives
up about 41 seconds in the projected schedule and saves 1.28 GiB of peak
reservation. All repeated losses matched at the printed precision. The wall
time estimate uses the mean timed training rate for 81,920,000 tokens and
scales the mean final validation time to 21 passes of 200 batches. It excludes
sandbox startup and checkpoint writes.

```sh
node benchmarks/shakespeare_char/modal.cjs microbatch-sweep "$PARENT_IMAGE"
results=build/release-checks/shakespeare-char-microbatch-sweep
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-microbatch-sweep.tar.gz -C "$results"
```

### Accumulate selection gradients into one buffer

The packed attention projection feeds three `select` operations. Each used to
create a zero-filled gradient the size of the packed projection and add its
contribution to one slice. Backward then merged the three full-size gradients.
The new unary rule accumulates those contributions into slices of one buffer
owned by the current backward pass. A gradient that arrived through another
rule can share storage, so that case uses the usual out-of-place merge.

| Six-layer A10G BF16 measurement | Separate selection gradients | Shared gradient buffer |
| --- | ---: | ---: |
| Mean training tokens/sec, two 128-update runs | 129,611 | 137,289 |
| Peak allocator reservation | 1.58 GiB | 1.46 GiB |
| Backward allocation requests across update 2 | 2,296 | 2,104 |
| Bytes requested across those backward passes | 9,132,519,584 | 7,320,580,256 |
| Full-projection merge launches at update 32 | 96 | 0 |
| Summed GPU kernel time at update 32 | 115.909 ms | 110.212 ms |

The candidate improved throughput by 5.92% and saved 120 MiB of peak
reservation. Backward requested 1.69 GiB fewer bytes across all eight
microbatches of update 2. This counts requests to the caching allocator.
Both warmed traces had zero driver allocations. Both trial pairs matched
every logged loss, and their final validation loss was `2.42160605`.
The first pair had byte-identical update-128 checkpoints. The CPU suite,
fuzzing, isolated LuaRock install, and T4 CUDA suite passed.

Use the source archive with `snowmoon/autograd/backward.lua` and
`snowmoon/ops/primitives/views.lua` from before this change. The comparison
keeps the six-layer recipe fixed at microbatch 8, effective batch 64, and
20% dropout. The result archive contains training logs, allocation counts,
and the warmed Nsight traces.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-select-accumulation "$BENCHMARK_IMAGE" \
  build/release-checks/shakespeare-char-before-select-accumulation-source.tar.gz
results=build/release-checks/shakespeare-char-select-accumulation-comparison
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
```

### Direct CUDA updates to gradient slices

The shared projection gradient used a pointwise kernel to add each slice and
a copy kernel to scatter the result back. The new CUDA kernel reads the source
and destination strides together and adds directly into the private gradient
buffer. The shortcut covers float32 CUDA slices up to rank four with separate
source storage. Other cases use the existing addition and copy.

Two 128-update BF16 pairs on one A10G used the same six-layer model, seed,
effective batch of 64, microbatch of 8, 20% dropout, and eight FP32 validation
batches. The same sandbox ran LibTorch twice with the matched fixture.

| Measurement | Snowmoon add and copy | Snowmoon direct slice update | LibTorch 2.10 |
| --- | ---: | ---: | ---: |
| Mean training tokens/sec | 140,996 | 143,875 | 130,894 |
| Peak allocator reservation | 1.46 GiB | 1.44 GiB | 0.71 GiB |
| Mean final validation time | 0.523 s | 0.532 s | 0.375 s |
| Final validation loss | 2.42278811 | 2.42278811 | 2.42356313 |

The direct slice update improved Snowmoon throughput by 2.04% and saved
27 MiB of peak reservation. It trained 9.92% faster than LibTorch in this
matched BF16 workload. Each engine reports reservation through its own
allocator and includes its own input staging in training throughput.
Both Snowmoon pairs matched every logged loss. The first pair produced
byte-identical update-128 checkpoints. Against LibTorch, the maximum logged
loss difference was 0.00396022 nats and the final validation difference was
0.00077502 nats.

The warmed trace at update 32 shows 144 add-and-copy pairs (5.657 ms total)
replaced by 144 direct slice updates (2.880 ms). Total launches fell from
5,397 to 5,253. Across the eight backward passes of update 2, the caching
allocator received 144 fewer requests and 432 MiB fewer requested bytes.
The CPU suite, CPU fuzzing, isolated LuaRock install, and T4 CUDA suite passed.

The comparison selects the add-and-copy baseline inside the same engine
source. Use the existing benchmark image with the BF16 LibTorch harness.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-select-slice "$BENCHMARK_IMAGE"
results=build/release-checks/shakespeare-char-select-slice-comparison
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
```

### Where training memory is held

The A10G diagnostic samples microbatch 4 of update 4 using the six-layer BF16
recipe. It separates outstanding requested bytes, padding added when requests
are rounded to a block size, and free blocks held by the caching allocator.
A second run collects at the end of forward and backward while the loss still
owns its graph. Both runs match the uninstrumented Snowmoon losses.

| Snapshot before softmax recomputation | Requested | Rounding | Cached free |
| --- | ---: | ---: | ---: |
| End of forward after collection | 923.0 MiB | 49.1 MiB | 500.9 MiB |
| End of backward before collection | 1,383.9 MiB | 64.7 MiB | 24.5 MiB |
| End of backward after collection, graph still reachable | 923.0 MiB | 49.1 MiB | 500.9 MiB |
| After the microbatch releases the graph | 165.5 MiB | 24.6 MiB | 1,282.9 MiB |

The end-of-backward snapshot held 461 MiB of collectible temporaries and
758 MiB of graph-dependent requests. Attention accounted for 396.6 MiB, or
52% of the memory released when the graph went away. Across six layers, the
attention score, softmax output, and dropout output each occupied 72 MiB.
Causal softmax also retained 72 MiB of unnormalized exponentials and
0.56 MiB of row statistics.

The uninstrumented four-update Snowmoon run reserved 1.44 GiB, and the matched
LibTorch run reserved 0.71 GiB. Each allocator reports its own reservation.
The maximum logged loss difference was `0.00000936` nats. The phase breakdown
counts Snowmoon allocator requests, which cover tensor storage and scratch
allocated through it.

```sh
node benchmarks/shakespeare_char/modal.cjs memory-attribution "$BENCHMARK_IMAGE"
results=build/release-checks/shakespeare-char-memory-attribution
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
```

### Recompute causal softmax exponentials

CUDA causal softmax keeps the original scores and each row's maximum and
inverse denominator. Backward now rebuilds the unnormalized exponential
from the saved score and maximum at the same float32 rounding boundary.
This removes one 12 MiB buffer per layer for a microbatch of eight at
context 256. The diagnostic confirmed exactly 72 MiB fewer requested
bytes at the end of forward.

| A10G six-layer BF16 | Save exponentials | Recompute exponentials |
| --- | ---: | ---: |
| Peak reserved memory | 1.44 GiB | 1.36 GiB |
| Mean training tokens/sec, two 32-update runs | 140,468 | 142,014 |
| Causal softmax forward GPU time at update 32 | 3.563 ms | 2.402 ms |
| Causal softmax backward GPU time at update 32 | 5.668 ms | 5.265 ms |

Peak reservation fell by 83.25 MiB and throughput rose 1.10%. Both paired
runs matched every logged loss, and the first pair's update-32 checkpoints
were byte-identical. The CUDA regression checks the row-statistics allocation
size, a strided gradient seed, and two backward calls on the same result.

Use the archived pre-change `snowmoon/backend/cuda/kernels.lua` and
`snowmoon/backend/cuda/softmax.lua` for the baseline.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-attention-weights "$BENCHMARK_IMAGE" \
  build/release-checks/shakespeare-char-before-attention-weights-source.tar.gz
results=build/release-checks/shakespeare-char-attention-weights-comparison
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
```

### Fuse causal softmax and dropout

The CUDA fused path writes the dropped probabilities directly. Backward
recomputes the softmax exponentials and regenerates the dropout mask from the
same seed and logical index as the separate dropout op. The paired benchmark
switches only the fusion and uses the same six-layer BF16 recipe with
microbatch 8, effective batch 64, and 20% dropout.

| A10G measurement | Separate softmax and dropout | Fused softmax and dropout |
| --- | ---: | ---: |
| Mean training tokens/sec, two 32-update runs | 143,232 | 149,083 |
| Peak allocator reservation | 1.36 GiB | 1.25 GiB |
| Requested memory after forward collection | 851.0 MiB | 779.0 MiB |
| Total kernel launches at update 32 | 5,253 | 5,157 |

Fusion cut peak reservation by 108 MiB and improved training throughput by
4.08%. Both Snowmoon pairs matched all logged losses, and the first pair had
byte-identical checkpoints. The focused test also compares output and
backward gradients with the separate operations using an offset score view
and a strided upstream gradient. The CPU and T4 suites passed.

The same A10G sandbox ran a standalone LibTorch C++ reference. The
`attention_reference.cpp` probe forces either the math or FlashAttention
backend. Each backend receives the same BF16 queries, keys, values, upstream
gradient, causal mask setting, and zero dropout. It times forward and backward
together after warmup, using batch 8, six heads, and head width 64.

| Context | LibTorch math | LibTorch FlashAttention | Math peak reserved | FlashAttention peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.952 ms | 0.116 ms | 110 MiB | 42 MiB |
| 512 | 3.135 ms | 0.249 ms | 278 MiB | 74 MiB |

The maximum relative L2 error across the outputs and all three input
gradients was below 0.003. The C++ table measures the attention operator
with BF16 inputs prepared before timing. The Snowmoon table measures full
training steps with dropout.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-attention-dropout "$BENCHMARK_IMAGE"
results=build/release-checks/shakespeare-char-attention-dropout-comparison
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
```

### Release forward buffers during backward

The CUDA recipe uses a private tape for each microbatch. As backward finishes
a node, it removes the node and its reference in the traversal order.
The parameter leaves still receive their accumulated gradients. With
collection at the same midpoint, the private tape reduced requested memory
immediately after collection from 808.4 to 510.5 MiB. Peak reservation fell
by 12.1 MiB because the peak occurred before those blocks could be reused.

A separate A10G run kept the single-use tape and compared three collection
schedules. All variants used the same BF16 six-layer model at microbatch 8,
effective batch 64, and 20% dropout. Each schedule trained twice for
32 updates, with the execution order reversed on the second trial.

| Progress through backward at collection | Mean tokens/sec | Peak reserved |
| --- | ---: | ---: |
| Halfway | 148,060 | 1.24 GiB |
| One-third | 146,615 | 1.17 GiB |
| One-third and two-thirds | 146,891 | 1.12 GiB |

The recipe now uses one-third and two-thirds. Those two collections lowered
peak reservation by 122.9 MiB versus the single-use midpoint and cost 0.79%
of measured throughput. Including the benefit of the private tape with one
collection, the two changes saved 135.0 MiB of peak reservation versus the
earlier retained-graph path. All logged losses matched within each
experiment. The first set of checkpoints matched byte for byte across the
schedules and across the two tape modes in their respective comparisons.

The CPU, fuzz, T4 CUDA, and isolated LuaRock tests passed. The graph test
checks collection during traversal, stale saved values, and repeated
backward on a separately retained graph.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-single-use-backward "$BENCHMARK_IMAGE"
node benchmarks/shakespeare_char/modal.cjs compare-single-use-collections "$BENCHMARK_IMAGE"
node benchmarks/shakespeare_char/modal.cjs memory-attribution "$BENCHMARK_IMAGE" two-collections
```

### Attention replay experiment

Two checkpoint boundaries were tested on the same A10G six-layer BF16 recipe.
The probabilities boundary rebuilds the score matmul and dropped softmax
weights during backward. The full attention boundary also replays the
probability-by-value matmul. Both pass the original dropout seed to replay.
The first paired run within each experiment produced byte-identical
update-32 checkpoints, and all printed losses matched in both pairs.

| Backward configuration | Mean tokens/sec | Peak reserved |
| --- | ---: | ---: |
| Default, first comparison | 147,381 | 1.120 GiB |
| Replay probabilities | 139,763 | 1.167 GiB |
| Replay full attention | 135,890 | 1.173 GiB |
| Default, collection comparison | 144,747 | 1.120 GiB |
| Replay probabilities with collection at the end of forward | 129,735 | 1.080 GiB |
| Replay full attention with collection at the end of forward | 126,400 | 1.016–1.060 GiB |

With the usual collection schedule, forcing a diagnostic collection at the
end of forward found 72.56 MiB less retained storage for probability replay
and 144.56 MiB less for full attention replay. Before that collection, both
still had the same requested bytes as the default. Their higher peaks were
measured across the entire training run, which includes allocations made when
backward rebuilds the dropped intermediates.

Collecting explicitly before backward let full attention replay save
61–107 MiB of peak reservation across its two trials at a 12.7% throughput
cost. Probability replay saved 40.6 MiB at a 10.4% throughput cost. The
replay implementations live in the benchmark, with the CUDA training recipe
using the faster default path.

```sh
node benchmarks/shakespeare_char/modal.cjs compare-attention-replay "$BENCHMARK_IMAGE"
node benchmarks/shakespeare_char/modal.cjs compare-attention-replay-collect "$BENCHMARK_IMAGE"
```

### Run tiled attention on Snowmoon tensors

The benchmark calls LibTorch 2.10 FlashAttention forward and backward through
a small C ABI bridge loaded by LuaJIT FFI. It reads Snowmoon's strided Q, K,
and V views on the CUDA default stream, casts to BF16, and copies the result
and gradients into Snowmoon's float32 output buffers. The existing operator
registry and tape own dispatch and saved-input version checks. The bridge is
under `benchmarks/` and is activated only by this command.

The operator probe uses batch 8, six heads, and head width 64. Both paths use
the same packed QKV views and strided upstream gradient. The numbers average
two timed runs of 24 forward and backward passes per path, including casts
and copies. Allocator reservations are sampled after each timed run and
include both allocators for the bridge.

| Context | Snowmoon eager | Flash bridge | Eager reserved | Bridge reserved | Max relative L2 error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.862 ms | 0.587 ms | 85.1 MiB | 59.0 MiB | 0.00252 |
| 512 | 12.450 ms | 0.574 ms | 1,128.4 MiB | 113.8 MiB | 0.00257 |

The 512-token comparison exercises Snowmoon's general score and softmax
path. The current specialized causal softmax covers contexts up to 256.
FlashAttention works on tiles of scores and combines their softmax statistics,
so it avoids materializing the full score and probability tensors.

The full six-layer workload at context 256 used two 32-update trials per
path, ordered eager, bridge, bridge, eager. Both used microbatch 8,
effective batch 64, BF16 training matmuls, and zero dropout. Both evaluated
eight batches with the existing FP32 path before and after training.

| Metric | Snowmoon eager | Flash bridge |
| --- | ---: | ---: |
| Mean training tokens/sec | 150,332 | 170,030 |
| Final validation loss | 2.55457463 | 2.55475432 |
| Snowmoon allocator peak reserved | 1,095.8 MiB | 999.5 MiB |
| Combined allocator reservation after validation | 1,095.8 MiB | 1,061.5 MiB |

The bridge handled 1,536 forward and 1,536 backward calls per trial. Mean
throughput increased by 13.1%. The largest absolute training loss difference
was 0.00036773 nats, and final validation differed by 0.00017969 nats. The
combined reservation is an end-of-run sample of both allocator pools, with
62.0 MiB held by LibTorch.

This pilot used one A10G and 32 updates with dropout disabled. It gives a
target for a native tiled CUDA operator. Dropout parity with a fixed seed,
longer training, and peak memory across both forward and backward are still
required for evaluating a native candidate.

```sh
node benchmarks/shakespeare_char/modal.cjs flash-bridge im-K7Wgx1KuMGQVLLRd3XORhb
```

The archive `build/release-checks/shakespeare-char-flash-bridge.tar.gz`
contains the operator probe and all four training logs.

### Native tiled CUDA attention with seeded dropout

`tiled_attention.lua` runs Snowmoon's own CUDA kernels through NVRTC. The
prototype accepts equally shaped causal Q, K, and V with head width 64 and
uses BF16 Tensor Core instructions on compute capability 8.0 or newer. It
packs strided inputs once, keeps the running softmax maximum and normalizer
in float32, and writes one log-normalizer per query. Backward regenerates
scores and the seeded dropout mask per tile. Separate query-gradient and
key/value-gradient kernels write disjoint output tiles without atomics.
Snowmoon owns all allocations used in the comparison. The mathematical
approach and warp register layout are described in [FlashAttention-2](https://arxiv.org/abs/2307.08691)
and the [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type).

On A10G, the output and all three input gradients agreed with eager
within 0.00326 relative L2, across contexts 17, 256, and 512, with both
zero and 20% dropout. Packed QKV views and a strided upstream gradient
exercise the input offsets, strides, and the partial tile at 17. Repeating
the tiled calculation with the same seed produced identical results. The
probe also checks that backward rejects an in-place change to a saved output.

| Context | Eager forward + backward | Native tiled forward + backward | Eager reserved | Native reserved |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.867 ms | 0.467 ms | 85.1 MiB | 43.1 MiB |
| 512 | 14.219 ms | 1.169 ms | 1,224.4 MiB | 84.0 MiB |

The operator timings use 20% dropout and include input packing and gradient
packing. The allocator samples follow the timed loop. At 512, eager goes
through the general causal softmax path.

Two matched six-layer runs per variant used 32 updates, context 256,
microbatch 8, effective batch 64, BF16 training matmuls, 20% dropout, and the
same FP32 validation. The native training hook handled 1,536 forward and
1,536 backward calls per run.

| Metric | Eager | Native tiled |
| --- | ---: | ---: |
| Mean training tokens/sec | 147,117 | 157,201 |
| Peak allocated | 1,146.2 MiB | 984.0 MiB |
| Peak reserved | 1,146.8 MiB | 1,081.0 MiB |
| Final validation loss | 2.56217562 | 2.56220063 |

Mean throughput increased by 6.85%, and peak reservation fell by 65.8 MiB.
The maximum training loss delta was 0.00031987 nats. Final validation
differed by 0.00002501 nats.

```sh
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb verify
```

`tiled-attention` archives the kernel probe and the four paired training logs.
`verify` compares two tiled variants against a shared 128-update eager
baseline. One rounds the running softmax numerator to BF16 as it goes.
The other uses a second score pass so it can round the already normalized
weights, as eager does. Both keep score tiles in registers or shared memory
and use the same backward calculation. The training gates are an absolute
loss difference of at most 0.005 nats on every update and 0.002 nats on the
final FP32 validation. Both commands save logs under `build/release-checks/`.

| 128-update A10G run | Tokens/sec | Max training loss delta | Final validation loss | Final validation delta |
| --- | ---: | ---: | ---: | ---: |
| Eager | 148,226 | 0 | 2.42160605 | 0 |
| Round before normalization | 161,573 | 0.00930259 | 2.42011969 | 0.00148636 |
| Round after normalization | 157,123 | 0.00320232 | 2.42454582 | 0.00293977 |

Rounding after normalization lowered the 256-token output error with
20% dropout from 0.00204 to 0.00000571 relative L2. The query and key
gradient errors stayed around 0.0014. All 128 training losses passed the
per-update gate with the second pass, while final validation exceeded its
gate. The one-pass version exceeded the training gate on six updates.
Both versions reserved 1,081.0 MiB at peak. The benchmark hook remains the
entry point for both variants.

### Recompute the softmax row sum in backward

The frozen-batch probe runs 91 eager updates, then captures Q, K, V, the
dropout seed, and the upstream attention gradient from layers 1 and 6 on
the first microbatch of update 92. It replays those tensors through FP32
eager attention, BF16 eager attention, and both tiled backward variants.

The original backward derives the softmax row term from the dot product
of the upstream gradient and the attention output. This output incorporates
BF16-rounded weights. The revised backward recomputes the row sum from
unrounded softmax probabilities and the dropout-adjusted gradient within
score tiles. It retains one float per row in the existing scratch buffer.

| Frozen input | Shortcut relative L2 vs BF16 eager | Direct row sum relative L2 vs BF16 eager |
| --- | ---: | ---: |
| Layer 1 query gradient | 0.00131503 | 0.00002714 |
| Layer 1 key gradient | 0.00142766 | 0.00002744 |
| Layer 6 query gradient | 0.00224104 | 0.00000953 |
| Layer 6 key gradient | 0.00177579 | 0.00000987 |

Output and value gradients were bit-identical across the tiled backward
variants. Repeating the direct row sum also produced bit-identical output
and gradients. Its isolated runtime averaged 0.750 ms in the two trials,
compared with 0.784 ms for the shortcut. The shortcut timing varied from
0.732 ms to 0.835 ms across those trials.

| 128-update A10G run | Tokens/sec | Peak reserved | Final validation loss |
| --- | ---: | ---: | ---: |
| Eager | 148,312 | 1,146.8 MiB | 2.42160605 |
| Tiled with direct row sum | 151,282 | 1,081.0 MiB | 2.42259619 |

The largest training loss difference was 0.00225669 nats. Final validation
differed by 0.00099014 nats. Both met the existing acceptance gates. The
tiled variant used 65.8 MiB less peak reservation and ran 2.0% faster in
the matched run.

The native row-sum version is enabled by `tiled_attention = true` in an
`sm.nn.Attention` layer or by setting `SNOWMOON_CHAR_ATTENTION=tiled` with
`SNOWMOON_CHAR_MATMUL=bfloat16` in the Shakespeare-char recipe.

```sh
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb row-sum
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb row-sum-replay
```

The replay command compares the loss at update 2 and the full checkpoint
after a fresh-process restart. It also checks the attention identifier in
the checkpoint by trying to resume the same checkpoint in eager mode.

### Frozen optimizer update and 512-token throughput

The frozen benchmark runs update 92 from the same weights, AdamW moments,
token batches, and dropout state. It compares first-microbatch logits, the
full update loss and gradient norm, clipped parameter gradients by layer,
parameter deltas, and both AdamW moment groups. It writes packed QKV and
the upstream gradient from layers 1 and 6 to binary fixtures. Replay
checks the saved inputs against FP32 eager and tests a scalar Lua
double-precision reference on small cases. Six additional lengths test
the 256- and 512-token boundaries. At unaligned lengths the same-precision
reference explicitly rounds the operands of each attention matmul to
BF16, since eager cuBLAS fast-mode selection requires multiples of eight.

```sh
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb frozen
results=build/release-checks/shakespeare-char-frozen-attention
mkdir -p "$results"
tar -xzf build/release-checks/shakespeare-char-tiled-attention-frozen.tar.gz -C "$results"
```

On a CUDA host with BF16 support, run the fixture checks from the repository
root with the pinned LuaJIT. The saved inputs let this command skip the
91 updates needed to produce the original capture.

```sh
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
NVIDIA_TF32_OVERRIDE=0 "$runner" benchmarks/shakespeare_char/frozen_attention.lua check "$results"/*.smattn
```

On A10G, eager and tiled update-92 loss differed by 0.00000032 nats.
Relative L2 error was 0.0000371 for the captured logits, 0.000384 for
the model gradients, and 0.000606 for the parameter updates. The scalar
reference, saved-layer replay, and all six context boundary cases passed.
On both captured layers, the maximum absolute error against FP32 was the
same for eager and tiled BF16 at the reported precision, for the output
and all three input gradients.

With dropout disabled, two alternating measurements compared eager,
native tiled, and the LibTorch FlashAttention operator bridged into
Snowmoon. The operator timings include QKV packing, backward, synchronization,
and bridge casts and copies. The update timings are means of two trials,
with two warm-up and four timed updates per trial. Timed updates include
the input pipeline, autograd, gradient clipping, and AdamW. All three
variants use the same Snowmoon training loop, microbatch 8, and effective
batch 64. Validation and checkpoints are outside the timed workload.

| Context | Measurement | Eager | Native tiled | FlashAttention bridge |
| ---: | --- | ---: | ---: | ---: |
| 256 | Operator forward and backward | 1.086 ms | 0.631 ms | 0.681 ms |
| 256 | Full six-layer update | 108.11 ms | 106.26 ms | 94.19 ms |
| 512 | Operator forward and backward | 12.627 ms | 1.699 ms | 0.680 ms |
| 512 | Full six-layer update | 762.29 ms | 230.70 ms | 168.13 ms |

The 256-token operator timings varied across the paired trials. The
512-token FlashAttention bridge uses a separate LibTorch allocator. Its
combined end-of-run reservation was 1.59 GiB, a sample of two allocator
pools. The native tiled peak at zero dropout was 1.53 GiB.

With 20% dropout and the same seeds, one additional trial at each context
measured the two Snowmoon paths.

| Context | Eager tokens/sec | Tiled tokens/sec | Eager peak reserved | Tiled peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 148,082 | 151,109 | 1.12 GiB | 0.96 GiB |
| 512 | 38,623 | 139,193 | 5.14 GiB | 1.63 GiB |

The Nsight traces capture update 3 of the 512-token, 20% dropout runs.
Eager recorded 6,387 launches and 833.71 ms of summed GPU kernel time.
Native tiled recorded 3,075 launches and 225.09 ms. The table gives
kernel totals across the 48 uses of attention in the tiled update.

| Tiled kernel | GPU time per update |
| --- | ---: |
| Forward, including both score passes | 23.30 ms |
| Key and value gradients | 22.71 ms |
| Query gradient | 18.74 ms |
| Direct softmax row sum | 16.64 ms |
| QKV and upstream gradient packing | 3.99 ms |

The trace attributes 85.37 ms to native tiled attention, of which packing
accounts for 4.7%. The forward and gradient kernels are the first place to
inspect tile reuse. The duration of each forward score pass is included in
the same kernel total. The 512-token runs here are short throughput checks,
and the frozen optimizer comparison uses 256 tokens.

### Matched 512-token training for 32 updates

One paired A10G run used context 512, microbatch 8, effective batch 64,
BF16 training matmuls, and 20% seeded dropout. Both paths used the same
initial weights, batches, schedule, and eight FP32 validation batches.

| Attention | Training tokens/sec | Peak reserved | Update-32 validation |
| --- | ---: | ---: | ---: |
| Eager | 39,064 | 5.14 GiB | 2.56739914 |
| Native tiled | 124,718 | 2.76 GiB | 2.56743535 |

Tiled training ran 3.19× as fast with 46.3% lower peak reservation. Tiled
reservation was higher in this run than in the four-update throughput
trial. The largest training loss difference was 0.00006607 nats and
final validation differed by 0.00003621 nats. Both passed the existing
0.005 and 0.002 nats gates, respectively.

```sh
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb context-512
```

Set `SNOWMOON_CHAR_CONTEXT=512`, `SNOWMOON_CHAR_ATTENTION=tiled`, and
`SNOWMOON_CHAR_MATMUL=bfloat16` to use this configuration in the example.

### Query-gradient register pressure

The archived A10G trace showed 255 registers per thread in query backward.
The candidate keeps the inner four Tensor Core matrix-multiply iterations in
a loop for the two score products in query backward. The baseline unrolls
them. Each variant uses the direct softmax row sum and the same BF16
rounding. The source change lives in the benchmark.
[CUDA loop unrolling](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#pragma-unroll)

Both variants produced byte-identical outputs and gradients for the saved
layers and all synthetic checks, including partial tiles. The A10G timing
ordered the runs baseline, candidate, candidate, baseline at each context.
Each trial used two warm-up updates and four timed updates with microbatch
8, effective batch 64, and 20% seeded dropout.

| Measurement | Unrolled | Kept as a loop |
| --- | ---: | ---: |
| Query backward registers per thread | 255 | 128 |
| Query backward GPU time across one 512-token update | 18.32 ms | 27.65 ms |
| 512-token update, paired mean | 233.13 ms | 241.08 ms |
| 256-token update, paired mean | 107.96 ms | 110.25 ms |

Peak allocator reservation matched between the two variants at each length.
The traces report zero local bytes per thread for this kernel in both
variants. Nsight Compute was unavailable in the image, so register counts
are launch metadata, and achieved occupancy and stall reasons remain
unmeasured. The candidate decreased register use and increased runtime.
The validated training path uses the unrolled kernel.

This command reuses the two packed layer snapshots in the frozen-attention
archive. It saves the byte-comparison logs, paired timings, and the two
512-token Nsight Systems traces.

```sh
node benchmarks/shakespeare_char/modal.cjs tiled-attention im-K7Wgx1KuMGQVLLRd3XORhb query-registers
```

### Matched BF16 throughput after attention replay

The `current` mode runs 32 updates per trial with the six-layer, 256-token
recipe on one A10G. Both engines use BF16 matmuls with FP32 storage, seeded
20% dropout, and microbatch 8 with effective batch 64. The trials run in the
order LibTorch, Snowmoon, Snowmoon, LibTorch. Each measures training wall time
including input staging and the first update. Validation and profiling are
separate. A separate three-update run captures the second update per engine.

```sh
node benchmarks/shakespeare_char/modal.cjs matched-throughput "$BENCHMARK_IMAGE" current
results=build/release-checks/shakespeare-char-matched-throughput-current
mkdir -p "$results"
tar -xzf "$results.tar.gz" -C "$results"
for engine in libtorch snowmoon; do
  sqlite3 "$results/$engine-bf16.sqlite" < benchmarks/shakespeare_char/matched_profile.sql
done
```

| Measurement | Snowmoon | LibTorch 2.10.0 |
| --- | ---: | ---: |
| Trial 1 training tokens/sec | 147,727 | 131,555 |
| Trial 2 training tokens/sec | 147,317 | 133,096 |
| Mean training tokens/sec | 147,522 | 132,326 |
| Final validation loss | `2.56217562` | `2.56219012` |
| Peak allocator reservation during training | 1.120 GiB | 0.709 GiB |
| Traced update GPU kernel time | 97.946 ms | 106.619 ms |
| Traced update GPU kernel and copy span | 118.129 ms | 123.685 ms |
| Device-to-device copies in traced update | 48 | 192 |

Snowmoon trained 11.5% faster in these short trials. The maximum training loss
difference across either pair was `0.00023204` nats. Both traces launched 2,880
BF16 GEMMs and made nine device-to-host reads. The trace reports gaps of
19.530 ms for Snowmoon and 10.744 ms for LibTorch between recorded kernel or
copy work. These gaps are timeline measurements. They can include time spent
waiting for host work or scheduling. Both allocators report their own memory
accounting. The Snowmoon peak allocated and reserved values were close, so
identifying live buffers at the peak can narrow the remaining memory difference.

The prepared image was `im-hW8Ax3ZwhCUkMbBDFRdt2N`. The run log is
`build/release-checks/shakespeare-char-current-throughput-a10g.log`.

### Live allocations at the BF16 memory peak

The `peak-memory` mode runs the same 32-update Snowmoon workload twice on
one A10G. One run uses the normal allocator. The second records the requested
size, block capacity, and region of each allocation and subtracts it when the
LuaJIT finalizer returns it to the pool. Fixed counters record the regions at
the instant allocated bytes reach a new peak.

```sh
node benchmarks/shakespeare_char/modal.cjs peak-memory "$BENCHMARK_IMAGE"
tar -xOf build/release-checks/shakespeare-char-peak-memory.tar.gz peak.log
```

The peak occurred in backward on the first microbatch of update two.
The allocator held `1,091.40 MiB` of requested live storage and `54.81 MiB`
of rounding, with `0.06 MiB` of free cached blocks. The instrumented run and
control produced the same logged losses, gradient norms, learning rates, and
allocator peaks. The two largest groups held 47% of allocated bytes.

| Region where the live buffers were allocated | Allocated MiB at peak |
| --- | ---: |
| Backward | 282.03 |
| Attention forward | 258.75 |
| Layer normalization forward | 123.50 |
| Gradient clipping and other update work | 94.44 |
| AdamW | 94.30 |
| Feed-forward linear layers | 90.00 |
| Other forward operations | 82.54 |
| GELU forward | 72.00 |
| Setup | 48.65 |

Each group identifies the allocation site. A buffer allocated during
attention's forward pass can remain live while backward is running. This
measurement counts Snowmoon's allocator only. The near-empty free cache at
the peak shows why trimming it has little effect on this workload's peak.
The full run used the prepared image `im-hW8Ax3ZwhCUkMbBDFRdt2N` and is logged
in `build/release-checks/shakespeare-char-peak-memory-a10g.log`.

### Save wide LayerNorm row statistics

On a single-use training tape, the wide CUDA LayerNorm keeps one mean and
one standard deviation per row. Backward subtracts that mean from the
original input using the same float32 rounding. The tape checks the
input's storage version. Retained tapes use the saved centered values so
their backward rules can use the original snapshot after an input write.

```sh
results=build/release-checks/layer-norm-row-stats
node benchmarks/shakespeare_char/modal.cjs compare-layer-norm-stats "$BENCHMARK_IMAGE" \
  "$results/baseline.tar.gz"
mkdir -p "$results/a10g"
tar -xzf build/release-checks/shakespeare-char-layer-norm-stats-comparison.tar.gz -C "$results/a10g"
```

The baseline archive contains the four LayerNorm dispatch and kernel source
files from before the change. Each layout ran 32 updates twice on the same
A10G in centered, statistics, statistics, centered order. The rows below
use mean throughput and the highest peaks from the two repeats.

| Measurement | Centered values | Row statistics |
| --- | ---: | ---: |
| Training tokens/sec | 141,291 | 139,540 |
| Peak allocated | 1,146.21 MiB | 1,100.92 MiB |
| Peak reserved | 1,146.78 MiB | 1,175.98 MiB |
| LayerNorm requested at the instrumented allocation peak | 117.10 MiB | 78.20 MiB |

Peak allocated memory fell by 45.30 MiB, and measured throughput fell by
1.24%. Peak reservation rose by 29.20 MiB in the first candidate run and
0.20 MiB in the second. At the instrumented allocation peak, the free
cache grew from 0.06 to 45.56 MiB.
Nsight measured 104 wide LayerNorm launches in each direction for the
captured update. Forward kernel time went from 2.546 to 2.288 ms.
Backward kernel time went from 3.123 to 3.174 ms.

The first pair's update-32 checkpoints were byte-identical, and all
training and validation losses matched in both repeats. The instrumented
losses and gradient norms also matched. The CUDA test checks identical
gradients with strided seeds, reduced storage, version checks through
aliases, and the snapshot behavior of retained tapes. It passed on A10G
and T4.

Open `examples/shakespeare-layer-norm-memory.ipynb` from Snowmoon Notebook
in the extracted results directory to compare these measurements.

### Full-size Shakespeare checkpoint replay

Run the six-layer model on the complete Tiny Shakespeare corpus for 500
updates with context 256, batch 64, microbatch 8, BF16 matmuls, and 20% dropout.
Then run the same recipe in two processes with a checkpoint boundary at update
250. Compare all 500 logged losses, gradient norms, and learning rates, then
compare the complete final checkpoint byte for byte. This exercises the
training loop, validation, and optimizer restart together.

```sh
node benchmarks/shakespeare_char/modal.cjs project-replay "$BENCHMARK_IMAGE"
tar -xOf build/release-checks/shakespeare-char-project-replay.tar.gz full.log
```

The A10G run processed 8,192,000 tokens per training path. All 500 logged
updates and the final checkpoint matched. On 32 held-out batches, the loss
fell from `4.30691302` to `2.06913203` at update 250 and `1.71373988` at update
500 in both runs. The uninterrupted run took 55.0 seconds of training and
peaked at 1.120 GiB reserved. The fresh process peaked at 1.148 GiB reserved
during updates 251–500. This checks a restart through update 500 and uses the
same model and optimizer recipe throughout.

### CPU training in the notebook

The notebook runs a two-layer CPU recipe on the same corpus. A sampling
profile of eight warmed updates attributed 44% of samples to the generic
binary elementwise loop. The CPU backend now indexes contiguous operands
directly when neither operand needs strided or repeated reads. It also has
direct loops for contiguous tensors paired with a Lua scalar.

Two alternating pairs of ten warmed updates on the notebook recipe used
single-threaded OpenBLAS. The baseline took 13.43–16.63 CPU seconds and the
new path took 4.77–7.07. All logged losses, gradient norms, validation scores,
and final checkpoints matched exactly. The local logs and profile are under
`build/release-checks/shakespeare-project-cpu/` and
`build/release-checks/shakespeare-notebook-cpu-profile-lines.log`.
