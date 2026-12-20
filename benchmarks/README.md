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
