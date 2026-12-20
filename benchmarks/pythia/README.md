# Pythia-14M verification

This harness runs the published GPT-NeoX checkpoint on two fixed token sequences.
The reference reads the same file independently with LibTorch and widens the
stored FP16 tensors to FP32. Snowmoon compares the embedding, rotated queries,
attention outputs, feed-forward outputs, residuals, full logits, and one AdamW
update. A second AdamW check supplies the exact LibTorch gradients to isolate
optimizer arithmetic from differences accumulated during forward and backward.

Run the commands from the Snowmoon checkout. The reference compiler needs
LibTorch and the nlohmann JSON headers. The engine uses its usual LuaJIT build.

```sh
out=build/release-checks/pythia-14m
mkdir -p "$out"
revision=94f7c35d5e9f2e9bac8ca839329f505b4d007d5d
curl -fL "https://huggingface.co/EleutherAI/pythia-14m/resolve/$revision/model.safetensors" \
  -o "$out/model.safetensors"
printf '%s  %s\n' 116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1 \
  "$out/model.safetensors" | shasum -a 256 -c

LIBTORCH=/path/to/libtorch
JSON_INCLUDE=/path/to/include
c++ -std=c++17 -O2 -I"$LIBTORCH/include" -I"$LIBTORCH/include/torch/csrc/api/include" \
  -I"$JSON_INCLUDE" benchmarks/pythia/reference.cpp \
  -L"$LIBTORCH/lib" -Wl,-rpath,"$LIBTORCH/lib" -ltorch -ltorch_cpu -lc10 -o "$out/reference"
"$out/reference" "$out/model.safetensors" benchmarks/pythia/tokens.txt "$out/trace.bin"

snowmoon run benchmarks/pythia/verify.lua \
  "$out/model.safetensors" benchmarks/pythia/tokens.txt "$out/trace.bin" cpu
```

Pass `cuda` on the last line to compare a CUDA run against the same trace.
Set `NVIDIA_TF32_OVERRIDE=0` to reproduce the CUDA run. The trace is about
218 MiB because it retains every gradient, moment, and updated parameter.
The optional `--fp64` argument to the reference binary generates a separate
higher-precision trace for numerical diagnostics. Both traces store the
comparison values as FP32.

The fixture uses the architecture and names at the pinned revision. Token
IDs in the text file are zero-based and are converted at Snowmoon's indexing
boundary. The optimizer settings are fixed for this one-step check.
