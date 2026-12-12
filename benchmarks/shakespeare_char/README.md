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
