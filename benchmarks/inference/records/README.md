# CUDA inference baselines

Historical measurements from the [inference benchmark suite](../README.md).
The numbers apply to the workloads and source snapshots below.

## Mistral 7B runtime comparison

One RTX 4090 with 49,140 MiB VRAM, NVIDIA driver 610.57.04, PyTorch
2.8.0+cu128, and Transformers 4.56.2. LibTorch used the ATen CUDA
libraries from the same PyTorch distribution. All runtimes used
Mistral-7B-v0.3, revision `7e728d76bdbc28c23c0ff5de71bf45663be9ff36`,
with BF16 weights and a batch of one. Snowmoon ran a working tree based
on `628a9a616f584892e4f20a67ec8b0ba98462e830`, with packed projections,
direct BF16 GEMMs, a fused gate, 4,096-token prefill chunks, and a
preallocated KV cache. The archived record includes source and executable
hashes.

Each runtime measured three warmed requests with fresh logical caches,
the same synthetic prompt, and 256 greedy predictions. Timings are
medians and exclude model loading. Pool reserve is the maximum reported
by the runtime's allocator.

| Prompt tokens | Runtime and cache | Total, s | First token, ms | Decode, ms/token | Peak pool reserve, GiB | Matching prefix vs PyTorch |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | Snowmoon, preallocated | 5.178 | 204.4 | 19.50 | 19.99 | 1/256 |
| 2,048 | PyTorch + Transformers, growing | 6.545 | 208.8 | 24.85 | 14.16 | 256/256 |
| 2,048 | LibTorch, growing | 4.851 | 211.3 | 18.20 | 14.29 | 256/256 |
| 2,048 | LibTorch, preallocated | 4.759 | 211.8 | 17.83 | 14.39 | 256/256 |
| 24,576 | Snowmoon, preallocated | 9.203 | 3572.8 | 22.20 | 26.65 | 256/256 |
| 24,576 | PyTorch + Transformers, growing | 10.637 | 3633.2 | 27.47 | 20.62 | 256/256 |
| 24,576 | LibTorch, growing | 10.617 | 3626.3 | 27.42 | 21.67 | 256/256 |
| 24,576 | LibTorch, preallocated | 8.981 | 3627.7 | 20.99 | 23.76 | 256/256 |

The 2K Snowmoon request diverged at the second token. Its timings
cover a different continuation. The 24K run matched all 256 tokens.
These fixed synthetic inputs provide limited evidence about output quality.
See [summary JSON](mistral-matched.json). The full run is
`2026-12-30T171756Z-vast-mistral7b-matched` in the archive.

## Sustained decode and scratch reuse

A later A/B run used the same recorded GPU and checkpoint, preallocated
caches, and fixed decode inputs. Each runtime completed two timed requests
per workload. Timings are medians. Peak device memory was sampled every
250 ms across model loading and both requests. The 10.74B stress model
copies 16 layers from the pretrained 7.25B model.

| Workload | Runtime | First token, s | Decode, ms/token | Sampled device peak, GiB |
| --- | --- | ---: | ---: | ---: |
| Pretrained, 24,576 prompt + 2,048 decode | Snowmoon control | 3.52 | 22.62 | 21.77 |
| Pretrained, 24,576 prompt + 2,048 decode | Snowmoon with scratch reuse | 3.57 | 21.55 | 20.78 |
| Pretrained, 24,576 prompt + 2,048 decode | LibTorch | 3.58 | 21.57 | 24.23 |
| Synthetic, 16,384 prompt + 1,024 decode | Snowmoon control | 3.21 | 31.21 | 30.87 |
| Synthetic, 16,384 prompt + 1,024 decode | Snowmoon with scratch reuse | 3.22 | 30.07 | 28.42 |
| Synthetic, 16,384 prompt + 1,024 decode | LibTorch | 3.25 | 30.30 | 28.76 |

The 48-layer candidate matched every finite control logit over 16
fixed-input decode steps. That check compares the two Snowmoon paths.
See [summary JSON](mistral-sustained.json). The full protocol, per-trial
metrics, and source hashes are in `2026-12-31-vast-mistral-long-context`
in the archive.

## Earlier SmolLM prefill checks

On an NVIDIA L40S, SmolLM2-1.7B-Instruct with a 4,096-token synthetic
prompt took 3,464.9 ms with full logits and 2,629.5 ms with 512-token
chunked prefill. Peak Snowmoon allocator usage was 17.06 and 13.71 GiB,
respectively. The FP32 comparison used three paired trials, with a
matching first token and a relative L2 logit difference of `5.85e-6`.
On three short prompts, SmolLM3-3B matched LibTorch's first token with a
maximum relative L2 logit error of `4.69e-7`. The archived
`smollm-development.md` contains checkpoint pins, commands, and the
long-context runs.

## Evidence archive

The original evidence snapshot is commit
`0980747c82cf76f629feed6bb7b6e347f27f37ac` on the local
`archive/inference-full-evidence` branch. Its exported archive contains
all 107 files from this batch, including per-trial logs, token traces,
profiles, source hashes, and exploratory runs. Archive SHA-256:
`19209cc5dc589faac2dc264e48df2a09aca0076eee68bea52c4612c03fad6ae2`.
