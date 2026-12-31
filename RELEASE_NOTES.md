# Snowmoon 0.1.1

Release tag **`v0.1.1`**.

LuaRocks package version **`0.1.1-1`**.

- Improve CUDA BF16 prefill and decode with cached attention kernels, scratch
  reuse, and earlier allocation-triggered collection.
- Add dense KV cache preallocation and direct CUDA loads for eligible mapped
  Safetensors payloads.
- Add a CUDA inference benchmark CLI with PyTorch and LibTorch comparisons,
  output parity checks, and timing, allocation, and device memory measurements.
  See the [recorded baselines](benchmarks/inference/records/README.md).
- Let the LuaRocks-installed launcher find LuaJIT on `PATH` when no bundled
  runtime or explicit override is present.

The qualification records below apply to Snowmoon 0.1.0.

## Snowmoon 0.1.0

Release tag: **`v0.1.0`**  
LuaRocks package version: **`0.1.0-1`**

Snowmoon 0.1.0 is the first public release of the LuaJIT machine-learning
engine. It includes eager tensors and autograd, neural-network layers and
optimizers, cached transformer inference and training adapters, versioned
checkpoints, CPU/CUDA execution, and the installed `snowmoon` launcher.

### Qualification and provenance

The release candidate was frozen and qualified as one paired engine/docs
snapshot. All five named hardware/backend profiles passed:

| Profile | Host and tested coverage |
| --- | --- |
| `macos-arm64` | macOS ARM64 CPU suite, fuzz, installed release, paired docs, pinned TinyStories-pretrained checks, DLPack/NumPy/LibTorch references, and GPT-2 restart replay. |
| `linux-x86_64` | Linux x86-64 CPU suite, fuzz, installed release, CUDA source-bundle check, release corpus/tokenizer, and GPT-2 restart replay. |
| `cuda-t4` | NVIDIA T4 (compute capability 7.5), CUDA FP32 operators and NVRTC compilation, installed CUDA release, and GPT-2 replay. |
| `cuda-bf16` | NVIDIA L4 (compute capability 8.9), CUDA FP32/BF16 paths, installed CUDA release, and pinned TinyStories inference, fine-tuning, long-context, and cache checks. |
| `nccl-2` | Two NVIDIA A10 GPUs with NCCL: topology restart, context-parallel ring/all-gather checks, and contiguous/zigzag timing sweeps at 1,024 and 2,048 tokens. |

All GPU qualification ran with NVIDIA driver `620.70.10`, driver API `13.5`,
and CUDA runtime/NVRTC `12.6`.

Qualification identity:

- Engine candidate archive SHA-256: `d971e506258eef89afa4f264530baa429dd14fe323a4141516832f59ed3c54f5`
- Docs candidate archive SHA-256: `0328baca0d4b129ca8a7098c0f17f154bf364b12fc3c4394e79b194778540f62`
- Candidate manifest SHA-256: `96490af79f5c1f2d8709028c465af31da41c178da1dc545f15a7c6b8891f5b88`
- Qualification matrix SHA-256: `0cf7eb1b1c149796f397f0105b16919ed53267b50861cc7d18efc646d6dcf0ea`
- Packaged source checksum: `44a921a2fe21370739ba70cdb6ddb43152910b5d200b9cb6bab599a5b52384bf`
- macOS ARM64 package build ID: `ccd5b8f292f3e56098d0c3236b9991dc241664feb9205fa1b0bfc87a5b5cb649`
- Linux x86-64 package build ID: `deec540ec8bb39e0ec373f9a256cf69a19baa6ce9005efe597df3a6c63960932`
- Paired LuaJIT revision: `b82d612fe6d4d9901e63cb9fb9d7ddd201b03180`

The qualification snapshots include dirty-worktree files. Their exact tested
sources are the candidate archives above, not the recorded Git base alone.
Release packaging and install documentation edits made after the freeze were
tested separately before publication.

### Install

#### Prebuilt installer (macOS ARM64 or Linux x86-64)

```sh
curl -fsSL https://github.com/snowmoonml/snowmoonml/releases/download/v0.1.0/install.sh -o snowmoon-install.sh &&
  sh snowmoon-install.sh
```

The installer verifies the platform bundle against its `.sha256`, installs
under `$HOME/.local` by default, and refuses to replace an unrelated launcher.
Choose a prefix or pin the release tag:

```sh
sh snowmoon-install.sh --prefix "$HOME/.local"
sh snowmoon-install.sh --version v0.1.0
```

Both prebuilt bundles were installed into clean prefixes and passed
`snowmoon doctor` and the bundled CPU quickstart. The Linux bundle was also
checked in an offline Ubuntu 24.04 container. To run the bundled example,
copy the `CPU example` command printed by the installer.

| Asset | SHA-256 |
| --- | --- |
| `install.sh` | `618f6d118666fc572d9d03e3a023986b6db9392ff96d01b17c64953c1087c144` |
| `snowmoon-macos-arm64.tar.gz` | `35eceea331d2447bd3305287ce00215f078e5ca83f9ef3598a7e69c41b8ab3bb` |
| `snowmoon-linux-x86_64.tar.gz` | `43f9e9e958ca9d53d427f68c48b3d394ecce314e9ac315f50e3e6c3db578e162` |

#### Source checkout

```sh
git clone https://github.com/snowmoonml/snowmoonml.git
cd snowmoonml
make install
```

Source builds require Git, GNU Make, a C compiler, and LuaRocks. Add
`~/.local/bin` to `PATH` if needed, then verify:

```sh
snowmoon --version
snowmoon doctor
snowmoon run examples/quickstart.lua
```

### Supported platforms and precision

- **CPU:** macOS ARM64 and Linux x86-64 are the release-qualified platforms.
- **CUDA:** NVIDIA T4 FP32, NVIDIA L4 FP32 and native BF16 matmul, and
  two-GPU NCCL on A10 are release-qualified. CUDA requires a compatible NVIDIA
  driver and CUDA toolkit/runtime; `snowmoon doctor --json` reports readiness.
- **Prebuilt bundles:** macOS ARM64 and Linux x86-64. The Linux bundle
  inherits the build host's glibc floor; use the source build on older libc
  systems.

### Known limits

- Eager execution is the stable v1 execution contract. `sm.jit`, automatic
  recomputation, and tiled attention cover documented eligible subsets;
  serialized Snowmoon JIT traces are not a stable format.
- Metal support is experimental; ROCm is experimental with offline compilation
  checks only, and GPU execution/training remains unvalidated. CUDA driver
  branches other than the qualified `620.70.10` line remain unverified.
- BF16 matmul requires native hardware support; devices without it report the
  documented capability error and use FP32 paths instead.
- Multi-node distributed training, FSDP/ZeRO, fused ring-attention kernels,
  broader ONNX/Hugging Face coverage, Unigram `tokenizer.json`, and Parquet-like
  loaders remain development surfaces.
- LibriSpeech CTC framework parity is tested, but recognition quality (WER) is
  an open research milestone. Long-context retrieval quality and older shard
  reclamation remain open follow-ups.
- ONNX export and Hugging Face model adapters cover the documented tested
  operators, families, and configuration fields.
