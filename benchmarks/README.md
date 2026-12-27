# Snowmoon benchmarks

Run `make -s bench` from the engine checkout. The suite uses seeded synthetic
batches and the same model constructors as the training examples. It needs
no dataset downloads.

```sh
make -s bench BENCH_MODE=check
make -s bench BENCH_DEVICE=cuda
make -s bench BENCH_DEVICE=cuda BENCH_MODE=time BENCH_CASE=gpt-256
SNOWMOON_CTC_CUDA=1 make -s bench BENCH_DEVICE=cuda BENCH_CASE=asr
```

| Case | Configuration | Main paths exercised |
| --- | --- | --- |
| `mnist` | 128 images, 784 inputs, 64 hidden units | Dense layers, ReLU, cross-entropy |
| `gpt-64`, `gpt-256` | Batch 2, two layers, width 64, context 64 or 256, 20% seeded dropout | Causal attention, tied embeddings, normalization, GELU |
| `kws` | 32 clips, 98 frames and 24 bands | Strided Conv1d, residual connection, mean and max pooling |
| `asr` | Four utterances of 53 to 96 frames with padding and repeated target tokens | Masking, Conv1d, CTC alignment and backward |
| `dlrm` | 64 examples, 13 dense inputs, four embedding tables | Empty and repeated-ID bags, dot-product feature interactions, binary loss |

The check compares one float32 training update with the CPU path, including
logits, loss, each parameter's gradient, updated weights, and both AdamW
moments. On CPU it repeats the same seeded update. Timing uses a fresh
process per case, three warmup updates, and seven timing samples. Each sample
covers one CPU update or 16 CUDA updates.
It reports median and range in wall-clock milliseconds per update, work per
second, and CUDA allocator peaks. The timed region includes forward,
backward, the optimizer, and device completion. Setup and input generation
run before the timer. Compare the same case, precision, CTC backend, and
hardware for performance regressions. Before interpreting a small difference,
repeat the baseline and candidate in alternating order and check their ranges.

CPU/CUDA parity can detect backend discrepancies. Use the independent
reference tests for code shared between devices. Use real, held-out data
for claims about learning quality.
[Independent GPT reference](../tests/gpt_reference.lua)
· [Shakespeare and LibTorch](shakespeare_char/README.md)
· [SmolLM2-135M checkpoint verification](smollm2/README.md)
· [Speech Commands](kws/README.md)
· [LibriSpeech](asr/README.md)
· [Recommendation and LibTorch](dlrm/README.md)

## Packed and padded Shakespeare batches

```sh
luajit benchmarks/stage4/packing_scale.lua cpu build/tiny-shakespeare.txt 32 16 37
luajit benchmarks/stage4/packing_scale.lua cpu build/tiny-shakespeare.txt 32 16 73
```

The benchmark uses the same six documents per update in both arms. The
packed arm uses whole-document packing, reset positions, and document
isolation at capacity 128. The padded arm right-pads to the longest document
in each update. Both mask targets outside the documents. Add `--cropped 64`
to include a padding-free cropped-layout arm, or `32` to vary the packed
capacity, and validate matched runs with:

```sh
luajit benchmarks/stage4/packing_scale_report.lua seed-37.log seed-73.log
```

The report requires the complete cropped/padded/packed comparison format,
matched design and distinct seeds, first-update logits/gradient parity,
complete held-out evaluation, counterbalanced execution order, and consistent
realized widths, slots, dense attention cells, and active targets. Compare
active targets per second, input slots, dense attention cells, and held-out
loss together; CPU results cover dense attention on the specific workload.
`benchmarks/stage4/context_extension_summary.lua` reads multiple
`context_extension_report.lua` JSONL rows and checks matched designs, unique
seed/context pairs, complete context cohorts, paired recall wins/losses, and
mean/min/max/sample standard deviation across seeds.

## Matched TinyStories context extension

Run the following with the repository's pinned LuaJIT after the TinyStories
checkpoint is available locally.

```sh
luajit benchmarks/stage4/verify_tinystories.lua build/pretrained/tinystories-1m benchmarks/stage4
luajit benchmarks/stage4/pretrained_retrieval.lua cpu build/pretrained/tinystories-1m
luajit benchmarks/stage4/pretrained_context_extension.lua cpu build/pretrained/tinystories-1m short 37 8 short.chk > short.log
luajit benchmarks/stage4/pretrained_context_extension.lua cpu build/pretrained/tinystories-1m long 37 8 long.chk > long.log
luajit benchmarks/stage4/context_extension_report.lua short.log long.log
```

Both arms start from the pinned weights and use the same supervised examples
and target counts. They process different numbers of input tokens. The
held-out evaluation measures four-choice retrieval and reports an erased-fact
control at each context. Set `SNOWMOON_RETRIEVAL_SUITE=extended` to use the
larger diverse suite (eight training cases and six held-out cases, 24 trials
per context) with its own dataset identity in validation and context-extension
logs. Use multiple seed pairs to check whether the result holds across training
orders. Record timings separately from the retrieval scores.

To verify restart, append a stop update to the training command and write
to a new checkpoint. Then run the same command in a fresh process with a
different output path, the final stop update, and the interrupted checkpoint
as the last argument. Compare the `UPDATE` records and final checkpoints
with the uninterrupted arm.

For a memory comparison at fixed context, use the same arm, seed and update
count and write each run to a separate checkpoint. The benchmark accepts:

- `SNOWMOON_CONTEXT_COLLECTION=auto|scope`. CPU defaults to `scope` and
  CUDA defaults to `auto`. `scope` collects unreachable Lua tensor storage
  after each update and between split microbatches.
- `SNOWMOON_CONTEXT_MICROBATCH=1|2`. Both settings use two examples and two
  active targets per optimizer update.
- `SNOWMOON_CONTEXT_REMAT=off|attention`. The training record includes
  the executed attention recomputation regions.

`MEMORY` rows show live tensor bytes around each completed update. The
training record includes the peak observed since the run began. Record
post-update bytes as well as peak bytes to distinguish memory retained
between updates from the cost of one update. Keep microbatch and
recomputation settings fixed when resuming for exact replay. The collection
policy may change at an update boundary. The comparison report checks the
ordered example IDs and execution policy as well as the training budget.

## Initial verification

The original five cases passed on CPU, on an A10G with CUDA 12.6 and 13.5, and on a
B200 with CUDA 13.5. Both cards passed the CUDA operator suite. The B200
selected `compute_100`, and the offline NVRTC test compiled the same base
and fused kernel sources for `compute_107`. Rubin still needs a hardware run.

The timing samples varied within each setup, so the first timings serve as
smoke measurements. The numerical checks compare the same first update
and provide the compatibility gate for this run.

## Benchmark design

| Project | Approach to use in Snowmoon |
| --- | --- |
| [TorchBench](https://github.com/pytorch/benchmark/blob/main/README.md) and [PyTorch compiler benchmarks](https://github.com/pytorch/pytorch/blob/main/benchmarks/dynamo/README.md) | Give each workload a fixed model and reusable batch, and check correctness separately from timing across device and precision settings. |
| [AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency/blob/main/docs/DOCUMENTATION.md) and [MLPerf Training](https://github.com/mlcommons/training/blob/master/README.md) | Use a fixed validation target and report wall-clock time to reach it on real data. Record the model, optimizer, data order, and evaluation schedule. |
| [NVBench](https://github.com/NVIDIA/nvbench/blob/main/README.md) | Benchmark individual kernels across shapes after an end-to-end trace identifies a bottleneck. |
| [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) | Report the settings with each result and keep different workload phases distinct. |
